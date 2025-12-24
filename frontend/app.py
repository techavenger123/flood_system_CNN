import streamlit as st
import requests
import folium
from streamlit_folium import st_folium

st.title("Flood Risk Map")

lat = st.number_input("Latitude", value=26.2)
lon = st.number_input("Longitude", value=91.7)

if st.button("Predict Flood Risk"):
    res = requests.post(
        f"http://127.0.0.1:9000/predict_location?lat={lat}&lon={lon}"
    ).json()

    st.write(res)

    m = folium.Map(location=[lat, lon], zoom_start=6)
    folium.Marker(
        [lat, lon],
        popup=f"Risk: {res['risk']}",
        icon=folium.Icon(color="red" if res["risk"]=="HIGH" else "green")
    ).add_to(m)

    st_folium(m)
