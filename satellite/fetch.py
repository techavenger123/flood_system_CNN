import planetary_computer as pc
import pystac_client
from shapely.geometry import box, mapping

def fetch_image(lon, lat, km=5):
    deg = km / 111.0
    geom = box(lon-deg, lat-deg, lon+deg, lat+deg)

    catalog = pystac_client.Client.open(
        "https://planetarycomputer.microsoft.com/api/stac/v1",
        modifier=pc.sign_inplace
    )

    search = catalog.search(
        collections=["sentinel-2-l2a"],
        intersects=mapping(geom),
        limit=1
    )

    item = next(search.items())
    return item.assets["B08"].href
