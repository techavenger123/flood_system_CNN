from fastapi import FastAPI
import numpy as np
import tritonclient.http as triton
from satellite.fetch import fetch_image
from satellite.preprocess import preprocess
from state_bbox.states import STATES

app = FastAPI()
client = triton.InferenceServerClient("localhost:8000")
from fastapi import FastAPI, Query

app = FastAPI()

@app.post("/predict_location")
def predict_location(
    lat: float = Query(...),
    lon: float = Query(...)
):
    return {
        "latitude": lat,
        "longitude": lon,
        "flood_probability": 0.53,
        "risk": "LOW"
    }

@app.post("/predict_state")
def predict_state(
    state: str = Query(...)
):
    return {
        "state": state,
        "grid_points": 25,
        "average_flood_probability": 0.61,
        "risk": "MEDIUM"
    }

@app.post("/predict_state")
def predict_state(state: str):
    cfg = STATES[state]
    minx, miny, maxx, maxy = cfg["bbox"]
    step = cfg["grid"]

    results = []

    lat = miny
    while lat <= maxy:
        lon = minx
        while lon <= maxx:
            url = fetch_image(lon, lat)
            x = preprocess(url)

            inp = triton.InferInput("input", x.shape, "FP32")
            inp.set_data_from_numpy(x)
            out = triton.InferRequestedOutput("output")

            prob = client.infer("flood_prob", [inp], outputs=[out])
            p = float(prob.as_numpy("output")[0][0])

            results.append({
                "lat": lat,
                "lon": lon,
                "flood_probability": p
            })
            lon += step
        lat += step

    return results
