import os
import flask
from flask import Flask, render_template, request
import sqlite3
import pickle
import base64
import requests
import joblib

# Sample data for dropdowns
data = [{'name': 'Delhi', "sel": "selected"}, {'name': 'Mumbai', "sel": ""}, {'name': 'Kolkata', "sel": ""}, {'name': 'Bangalore', "sel": ""}, {'name': 'Chennai', "sel": ""}]
months = [{"name": "May", "sel": ""}, {"name": "June", "sel": ""}, {"name": "July", "sel": "selected"}]
cities = [{'name': 'Delhi', "sel": "selected"}, {'name': 'Mumbai', "sel": ""}, {'name': 'Kolkata', "sel": ""}, {'name': 'Bangalore', "sel": ""}, {'name': 'Chennai', "sel": ""}, {'name': 'New York', "sel": ""}, {'name': 'Los Angeles', "sel": ""}, {'name': 'London', "sel": ""}, {'name': 'Paris', "sel": ""}, {'name': 'Sydney', "sel": ""}, {'name': 'Beijing', "sel": ""}]

app = flask.Flask(__name__)

# Assuming 'model' is your trained machine learning model



# Load the ML model (using joblib for larger models)
model = joblib.load("training/model.joblib") # Make sure to use joblib if it's a larger model
scaler = joblib.load("training/scaler.joblib")

# Function to get latitude and longitude using OpenWeatherMap
def get_lat_lon(city_name):
    key = os.getenv("OPENWEATHER_API_KEY")  # Set in environment
    url = f"http://api.openweathermap.org/geo/1.0/direct?q={city_name}&limit=1&appid={key}"
    response = requests.get(url).json()
    if response:
        return response[0]['lat'], response[0]['lon']
    return None, None

# Placeholder get_data function (replace with real one from training module)
def get_data(lat, lon):
    # In real application, use lat/lon to fetch weather data
    # Example placeholder data [temp, max_temp, wind_speed, cloud_cover, precipitation, humidity]
    return [30.5, 35.2, 10.0, 60.0, 2.5, 80.0]

@app.route("/")
@app.route('/index.html')
def index():
    return render_template("index.html")

@app.route('/register', methods=['POST'])
def register():
    name = request.form.get('name')
    email = request.form.get('email')
    subject = request.form.get('subject')

    conn = sqlite3.connect('floodcare.db')
    cursor = conn.cursor()
    cursor.execute('''CREATE TABLE IF NOT EXISTS volunteer (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        name TEXT, email TEXT, subject TEXT)''')
    cursor.execute("INSERT INTO volunteer (name, email, subject) VALUES (?, ?, ?)", (name, email, subject))
    conn.commit()
    conn.close()

    return render_template("index.html", registration_success=True)

@app.route('/plots.html')
def plots():
    return render_template('plots.html')

@app.route('/heatmaps.html')
def heatmaps():
    return render_template('heatmaps.html')

@app.route('/satellite.html', methods=['GET', 'POST'])
def satellite():
    if request.method == 'POST':
        place = request.form.get('place')
        date = request.form.get('date')

        for item in data:
            item["sel"] = "selected" if item["name"] == place else ""
        for item in months:
            item["sel"] = "selected" if item["name"] == date else ""

        text = f"{place} in {date} 2020"
        direc = f"processed_satellite_images/{place}_{date}.png"
    else:
        place = 'Delhi'
        date = 'July'
        text = f"{place} in {date} 2020"
        direc = f"processed_satellite_images/{place}_{date}.png"

    try:
        with open(direc, "rb") as image_file:
            image = base64.b64encode(image_file.read()).decode('utf-8')
    except FileNotFoundError:
        image = None
        text += " - Image not found."

    return render_template('satellite.html', data=data, image_file=image, months=months, text=text)

@app.route('/predict', methods=['POST'])
def predict():
    city = request.form['city']
    lat, lon = get_lat_lon(city)

    if lat is None or lon is None:
        return render_template('index.html', prediction="City not found.")

    features = get_data(lat, lon)
    prediction_result = model.predict([features])
    return render_template('index.html', prediction=prediction_result[0])

@app.route('/predicts.html', methods=["GET", "POST"])
def get_predicts():
    if request.method == "POST":
        cityname = request.form["city"]
        for item in cities:
            item['sel'] = 'selected' if item['name'] == cityname else ""

        # Use HERE API
        URL = "https://geocode.search.hereapi.com/v1/geocode"
        api_key = os.getenv('HERE_API_KEY')
        PARAMS = {'apikey': api_key, 'q': cityname}
        r = requests.get(url=URL, params=PARAMS)
        data_resp = r.json()

        if 'items' in data_resp and len(data_resp['items']) > 0:
            latitude = data_resp['items'][0]['position']['lat']
            longitude = data_resp['items'][0]['position']['lng']
            final = get_data(latitude, longitude)

            # Adjust precipitation for KNN if required
            final[4] *= 15

            # Predict using model
            knn_result = model.predict([final])
            pred = "Safe" if str(knn_result[0]) == "0" else "Unsafe"

            return render_template('predicts.html', cityname=f"Information about {cityname}", cities=cities,
                                   temp=round(final[0], 2), maxt=round(final[1], 2), wspd=round(final[2], 2),
                                   cloudcover=round(final[3], 2), percip=round(final[4], 2),
                                   humidity=round(final[5], 2), pred=pred)
        else:
            error_msg = "Invalid city name or no location data found."
            return render_template('predicts.html', cities=cities, cityname="Information about the city", error=error_msg)

    return render_template('predicts.html', cities=cities, cityname="Information about the city")

if __name__ == "__main__":
    app.run(debug=True)
