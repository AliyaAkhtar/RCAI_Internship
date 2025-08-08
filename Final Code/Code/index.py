from flask import Flask, request, render_template, redirect, url_for, jsonify
from pykml import parser
from shapely.geometry import Polygon
import ee
from datetime import datetime, timedelta
import calendar
import requests
import pickle
import numpy as np

app = Flask(__name__)

# Initialize Google Earth Engine
ee.Authenticate()
ee.Initialize(project="ee-aliya")

def extract_coordinates(field_file):
    """Extract coordinates of a field polygon from a KML file."""
    root = parser.parse(field_file).getroot()
    coordinates = []
    for placemark in root.Document.Placemark:
        if placemark.Polygon is not None:
            coords = placemark.Polygon.outerBoundaryIs.LinearRing.coordinates.text.strip()
            coords = coords.split()
            for point in coords:
                long, lat, _ = point.split(",")
                coordinates.append([float(long), float(lat)])
    return coordinates


# Helper function to get monthly filtered Sentinel-2 imagery
def get_sentinel2_monthly_image(coordinates, start_date, end_date):
    polygon = ee.Geometry.Polygon(coordinates)
    collection = (
        ee.ImageCollection("COPERNICUS/S2")
        .filterBounds(polygon)
        .filterDate(start_date, end_date)
        .filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", 20))  # Cloud masking
    )
    return collection.median().clip(polygon)

# Monthly indices calculation using GEE
def calculate_indices(coordinates, year, month):
    try:
        start_date = f"{year}-{month:02d}-01"
        end_date = f"{year}-{month:02d}-{calendar.monthrange(year, month)[1]}"
        image = get_sentinel2_monthly_image(coordinates, start_date, end_date)
        # Calculate all indices
        indices = {
            "NDVI": image.normalizedDifference(["B8", "B4"]).rename("NDVI"),  # NIR: B8, Red: B4
            "GNDVI": image.normalizedDifference(["B8", "B3"]).rename("GNDVI"),  # NIR: B8, Green: B3
            "NDMI": image.normalizedDifference(["B8", "B11"]).rename("NDMI"),  # NIR: B8, SWIR: B11
            "SAVI": image.select("B8").subtract(image.select("B4"))
                    .divide(image.select("B8").add(image.select("B4")).add(0.5))
                    .multiply(1.5).rename("SAVI"),  # NIR: B8, Red: B4
            "NDRE": image.normalizedDifference(["B8", "B5"]).rename("NDRE")  # NIR: B8, Red Edge: B5
        }
        # Compute mean values for each index
        mean_values = []
        for index_name, index_image in indices.items():
            mean_value = index_image.reduceRegion(
                reducer=ee.Reducer.mean(), geometry=image.geometry(), scale=30
            ).getInfo().get(index_name, None)  # Retrieve the value by the band's name
            mean_values.append(mean_value)
        return mean_values
    except Exception as e:
        print(f"Indices for {year}-{month} were not calculated: {e}")
        return [None, None, None, None, None]

def fetch_weather_data(api_key, location, year, month):
    """
    Fetch weather data for a given year and month.
    """
    base_url = "http://api.weatherapi.com/v1/history.json"
    # Start and end dates of the specified month
    start_date = datetime(year, month, 1)
    end_date = datetime(year, month, calendar.monthrange(year, month)[1])
    current_date = start_date
    delta = timedelta(days=1)

    # Accumulators for averaging
    weather_accum = {
        "avgtemp_c": [],
        "maxwind_kph": [],
        "totalprecip_mm": 0,
        "avghumidity": [],
        "sunshine_hours": []
    }

    while current_date <= end_date:
        date_str = current_date.strftime("%Y-%m-%d")
        params = {"key": api_key, "q": location, "dt": date_str}
        try:
            response = requests.get(base_url, params=params)
            response.raise_for_status()
            data = response.json()

            # Extract forecast details
            forecast = data.get("forecast", {}).get("forecastday", [])[0]
            astro = forecast.get("astro", {})
            day = forecast.get("day", {})

            # Calculate sunshine hours
            sunrise = astro.get("sunrise")
            sunset = astro.get("sunset")
            if sunrise and sunset:
                sunshine_duration = (
                    datetime.strptime(sunset, "%I:%M %p") - datetime.strptime(sunrise, "%I:%M %p")
                ).total_seconds() / 3600
            else:
                sunshine_duration = 0

            # Accumulate daily values
            weather_accum["avgtemp_c"].append(day.get("avgtemp_c", 0))
            weather_accum["maxwind_kph"].append(day.get("maxwind_kph", 0))
            weather_accum["totalprecip_mm"] += day.get("totalprecip_mm", 0)
            weather_accum["avghumidity"].append(day.get("avghumidity", 0))
            weather_accum["sunshine_hours"].append(sunshine_duration)

        except Exception as e:
            print(f"Error fetching data for {date_str}: {e}")

        current_date += delta

    # Calculate averages
    averaged_data = [
        sum(weather_accum["avgtemp_c"]) / len(weather_accum["avgtemp_c"]) if weather_accum["avgtemp_c"] else None,
        sum(weather_accum["avghumidity"]) / len(weather_accum["avghumidity"]) if weather_accum["avghumidity"] else None,
        weather_accum["totalprecip_mm"],
        sum(weather_accum["maxwind_kph"]) / len(weather_accum["maxwind_kph"]) if weather_accum["maxwind_kph"] else None,
        sum(weather_accum["sunshine_hours"]) / len(weather_accum["sunshine_hours"]) if weather_accum["sunshine_hours"] else None
    ]

    return averaged_data
# Function to extract area parameter from input KML file
def get_area(coordinates):
    ee_polygon = ee.Geometry.Polygon(coordinates)
    area_in_sq_m = ee_polygon.area().getInfo()
    return area_in_sq_m

def mean_coordinates(coordinates):
    long = 0
    lat = 0
    for point in coordinates:
        long += point[0]
        lat += point[1]
    location = f"{lat/len(coordinates)},{long/len(coordinates)}"
    return location

def predict_mean_yield(model, data):
    yields = []
    for feature_vector in data:
        if None in feature_vector:
            continue
        feature_array = np.array(feature_vector).reshape(1, -1)
        yield_prediction = model.predict(feature_array)[0]
        yields.append(yield_prediction)
    return np.mean(yields)

@app.route("/", methods=["GET", "POST"])
def index():
    if request.method == "POST":
        # Extract form data
        start_year = int(request.form["start_year"])
        start_month = int(request.form["start_month"])
        end_year = int(request.form["end_year"])
        end_month = int(request.form["end_month"])
        district = request.form["district"]
        field_file = request.files["field_file"]
        
        if not field_file:
            return jsonify({"error": "Please upload a KML file!"}), 400

        # Parse KML file and extract coordinates
        coordinates = extract_coordinates(field_file)
        area_in_sq_m = get_area(coordinates)
        
        # Prepare for monthly data processing
        start_date = datetime(start_year, start_month, 1)
        end_date = datetime(end_year, end_month, 1)
        current_date = start_date
        
        # Fetch and calculate weather data and indices
        prediction_data = []
        api_key = "efb3685cfdd64117aa0102758242911"
        location = f"{coordinates[0][1]},{coordinates[0][0]}"
        
        while current_date <= end_date:
            weather = fetch_weather_data(api_key, location, current_date.year, current_date.month)
            indices = calculate_indices(coordinates, current_date.year, current_date.month)
            prediction_data.append(weather + indices)
            
            # Move to next month
            if current_date.month == 12:
                current_date = datetime(current_date.year + 1, 1, 1)
            else:
                current_date = datetime(current_date.year, current_date.month + 1, 1)
        
        # Load model and make predictions
        if district == "Naushahro Feroze, Sindh":
            with open("linear_regression_sindh.pkl", "rb") as file:
                model = pickle.load(file)
        else:
            with open("linear_regression_punjab.pkl", "rb") as file:
                model = pickle.load(file)

        mean_yield = predict_mean_yield(model, prediction_data)

        # Return the result in JSON format
        return jsonify({
            "predicted_yield": mean_yield,
            "area": area_in_sq_m
        })
    
    # For GET requests, return a message
    return jsonify({"message": "Use POST to submit the form data"}), 200


if __name__ == "__main__":
    app.run(debug=True)
