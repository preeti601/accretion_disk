import base64
import io
import os
from pathlib import Path

# HEASARC queries use HTTPS; some Windows/Python installs lack a full CA store.
try:
    import certifi

    _ca_bundle = certifi.where()
    os.environ.setdefault("SSL_CERT_FILE", _ca_bundle)
    os.environ.setdefault("REQUESTS_CA_BUNDLE", _ca_bundle)
except ImportError:
    pass

import matplotlib
matplotlib.use('Agg')
import numpy as np
from astropy.coordinates import SkyCoord
from astropy.io import fits
import astropy.units as u
from astroquery.heasarc import Heasarc
from flask import Flask, request, jsonify, render_template
from matplotlib import pyplot as plt
from werkzeug.utils import secure_filename

from simulation import simulate_accretion_disk

ALLOWED_EXTENSIONS = {"fits", "fit"}
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data" / "nicer"
DATA_DIR.mkdir(parents=True, exist_ok=True)

app = Flask(__name__)

# -----------------------------
# ROUTES
# -----------------------------
@app.route("/")
def home():
    return render_template("index.html")

@app.route("/login")
def login():
    return render_template("login.html")

@app.route("/register")
def register():
    return render_template("register.html")

# -----------------------------
# SIMULATION API
# -----------------------------
def _encode_current_figure_png():
    buf = io.BytesIO()
    plt.savefig(buf, format="png", bbox_inches="tight")
    plt.close()
    buf.seek(0)
    return base64.b64encode(buf.read()).decode("utf-8")


def _disk_surface_density_figure(result):
    """Axisymmetric polar map of final surface density Σ(r) — a disk 'picture' from the simulation."""
    r_arr = np.asarray(result["radius"], dtype=float)
    sig = np.asarray(result["final_density"], dtype=float)
    theta = np.linspace(0, 2 * np.pi, 193)
    Rgrid, Tgrid = np.meshgrid(r_arr, theta, indexing="xy")
    z = np.ones((len(theta), 1), dtype=float) * sig.reshape(1, -1)

    fig = plt.figure(figsize=(6.5, 6.5))
    ax = fig.add_subplot(projection="polar")
    pcm = ax.pcolormesh(Tgrid, Rgrid, z, cmap="inferno", shading="auto")
    ax.set_title("Disk surface density (final state)", pad=20, fontsize=12)
    plt.colorbar(pcm, ax=ax, fraction=0.046, pad=0.1, label="Σ")

    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    return base64.b64encode(buf.read()).decode("utf-8")


@app.route("/run", methods=["POST"])
def run():
    data = request.get_json(silent=True) or {}

    result = simulate_accretion_disk(**data)

    times = [p["time"] for p in result["time_series"]]
    luminosities = [p["luminosity"] for p in result["time_series"]]

    plt.figure(figsize=(10, 5))
    plt.plot(times, luminosities, color="#2ecc71", linewidth=1.5)
    plt.xlabel("Time")
    plt.ylabel("Luminosity")
    plt.title("Accretion Disk Light Curve")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    image = _encode_current_figure_png()

    disk_image = _disk_surface_density_figure(result)

    return jsonify({"image": image, "disk_image": disk_image})


def allowed_file(filename):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


def generate_image_from_plot():
    buf = io.BytesIO()
    plt.savefig(buf, format="png")
    plt.close()
    buf.seek(0)
    return base64.b64encode(buf.read()).decode("utf-8")


def load_nicer_fits(file_path):
    with fits.open(file_path) as hdulist:
        times = None
        values = None

        for hdu in hdulist:
            if hasattr(hdu, "columns") and hdu.columns is not None:
                cols = [col.name.upper() for col in hdu.columns]
                if "TIME" in cols and ("RATE" in cols or "COUNT" in cols or "COUNTS" in cols):
                    data = hdu.data
                    times = data["TIME"]
                    if "RATE" in cols:
                        values = data["RATE"]
                    elif "COUNT" in cols:
                        values = data["COUNT"]
                    elif "COUNTS" in cols:
                        values = data["COUNTS"]
                    break

        if times is None or values is None:
            raise ValueError("Could not find TIME and RATE/COUNT columns in the FITS file.")

        plt.figure(figsize=(10, 5))
        plt.plot(times, values, color="#1f77b4")
        plt.xlabel("Time")
        plt.ylabel("Count Rate")
        plt.title("NICER Observation Light Curve")
        plt.tight_layout()

        return generate_image_from_plot()


def resolve_nicer_source(source):
    source = source.strip()
    if not source:
        raise ValueError("Source name or coordinates are required.")
    try:
        return SkyCoord.from_name(source)
    except Exception:
        try:
            return SkyCoord(source, unit=(u.hourangle, u.deg))
        except Exception as exc:
            raise ValueError(f"Unable to parse source name or coordinates: {source}") from exc


def query_nicer_catalog(source, radius=0.05):
    skycoord = resolve_nicer_source(source)
    heasarc = Heasarc()
    # Omit columns="*" so HEASARC returns stable, documented lowercase columns
    # (see astroquery DEFAULT_COLS for nicermastr).
    table = heasarc.query_region(
        skycoord,
        catalog="nicermastr",
        radius=radius * u.deg,
        maxrec=100,
    )
    if len(table) == 0:
        raise ValueError("No NICER observations found for this source.")
    return table


def _resolve_column(table, *candidates):
    """Return the actual column name in ``table`` matching one of ``candidates`` (case-insensitive)."""
    lookup = {name.lower(): name for name in table.colnames}
    for cand in candidates:
        if cand in table.colnames:
            return cand
        key = cand.lower()
        if key in lookup:
            return lookup[key]
    return None


def plot_nicer_catalog_results(table):
    time_col = _resolve_column(table, "time", "TIME", "mjd_start")
    exp_col = _resolve_column(table, "exposure", "EXPOSURE")
    if time_col is None or exp_col is None:
        raise ValueError(
            "NICER catalog query result is missing required columns (need time and exposure). "
            f"Got: {table.colnames}"
        )

    mjd_times = table[time_col]
    exposures = table[exp_col]

    plt.figure(figsize=(10, 5))
    plt.scatter(mjd_times, exposures, c="#1f77b4", edgecolors="k")
    plt.xlabel("MJD Start Time")
    plt.ylabel("Exposure (s)")
    plt.title("NICER HEASARC Catalog Observations")
    plt.tight_layout()
    return generate_image_from_plot()


@app.route("/nicer")
def nicer():
    files = [f.name for f in sorted(DATA_DIR.glob("*.fits"))]
    return render_template("nicer.html", files=files)


@app.route("/nicer/upload", methods=["POST"])
def nicer_upload():
    if "nicer_file" not in request.files:
        return jsonify({"error": "No file part"}), 400

    file = request.files["nicer_file"]
    if file.filename == "":
        return jsonify({"error": "No selected file"}), 400

    if file and allowed_file(file.filename):
        filename = secure_filename(file.filename)
        save_path = DATA_DIR / filename
        file.save(save_path)

        try:
            image = load_nicer_fits(save_path)
        except Exception as exc:
            return jsonify({"error": str(exc)}), 400

        return jsonify({"image": image, "filename": filename})

    return jsonify({"error": "Unsupported file type. Please upload a FITS file."}), 400


@app.route("/nicer/plot", methods=["POST"])
def nicer_plot():
    data = request.get_json(silent=True) or {}
    filename = data.get("filename")
    if not filename:
        return jsonify({"error": "No dataset file selected."}), 400

    file_path = DATA_DIR / filename
    if not file_path.exists():
        return jsonify({"error": "File not found."}), 404

    try:
        image = load_nicer_fits(file_path)
    except Exception as exc:
        return jsonify({"error": str(exc)}), 400

    return jsonify({"image": image})


@app.route("/nicer/query", methods=["POST"])
def nicer_query():
    data = request.get_json(silent=True) or {}
    source = data.get("source", "").strip()
    radius = data.get("radius", 0.05)
    if not source:
        return jsonify({"error": "Source name or coordinates are required."}), 400

    try:
        radius = float(radius)
    except Exception:
        return jsonify({"error": "Radius must be a number."}), 400

    try:
        table = query_nicer_catalog(source, radius=radius)
        image = plot_nicer_catalog_results(table)
    except Exception as exc:
        err = str(exc)
        if "CERTIFICATE_VERIFY_FAILED" in err or "SSL" in err.upper():
            err = (
                "HTTPS certificate verification failed while contacting HEASARC. "
                "Install/update the `certifi` package, or fix your system certificate store. "
                f"Details: {exc}"
            )
        return jsonify({"error": err}), 400

    name_c = _resolve_column(table, "name", "NAME", "object")
    obsid_c = _resolve_column(table, "obsid", "OBSID")
    time_c = _resolve_column(table, "time", "TIME", "mjd_start")
    exp_c = _resolve_column(table, "exposure", "EXPOSURE")
    title_c = _resolve_column(table, "title", "TITLE", "long_name", "target_name")

    if not all([name_c, obsid_c, time_c, exp_c]):
        return jsonify(
            {
                "error": "Unexpected NICER catalog schema: "
                + ", ".join(table.colnames),
            }
        ), 400

    summary = []
    for row in table:
        title_raw = row[title_c] if title_c else None
        if title_raw is not None and hasattr(title_raw, "strip"):
            title_str = title_raw.strip()
        elif title_raw is not None:
            title_str = str(title_raw).strip()
        else:
            title_str = ""

        summary.append(
            {
                "name": row[name_c],
                "obsid": int(row[obsid_c]) if row[obsid_c] is not None else None,
                "time": float(row[time_c]) if row[time_c] is not None else None,
                "exposure": float(row[exp_c]) if row[exp_c] is not None else None,
                "title": title_str,
            }
        )

    return jsonify({"image": image, "summary": summary})


# -----------------------------
if __name__ == "__main__":
    app.run(debug=True)