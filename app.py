from flask import Flask, request, render_template
import pickle
import numpy as np

app = Flask(__name__)

# Load trained model and encoders
model = pickle.load(open('sales_prediction_model.pkl', 'rb'))
store_encoder = pickle.load(open('store_encoder.pkl', 'rb'))
season_encoder = pickle.load(open('season_encoder.pkl', 'rb'))

@app.route('/')
def home():
    return render_template(
        'index.html',
        store_options=store_encoder.classes_,
        season_options=season_encoder.classes_,
        prediction_text='',
        summary=None,
        chart_labels=[],
        chart_values=[]
    )

@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Get form data
        previous_sales = float(request.form['previous_sales'])
        marketing_spend = float(request.form['marketing_spend'])
        product_price = float(request.form['product_price'])
        discount = float(request.form['discount'])
        competitor_distance = float(request.form['competitor_distance'])

        store_type = request.form['store_type']
        season = request.form['season']

        # Encode categorical features
        store_encoded = store_encoder.transform([store_type])[0]
        season_encoded = season_encoder.transform([season])[0]

        # Prepare features for model
        features = np.array([[previous_sales, marketing_spend,
                              product_price, discount,
                              store_encoded, season_encoded,
                              competitor_distance]])

        # Make prediction
        prediction = round(model.predict(features)[0], 2)

        # Prepare summary dictionary
        summary = {
            "Previous Sales": previous_sales,
            "Marketing Spend": marketing_spend,
            "Product Price": product_price,
            "Discount (%)": discount,
            "Competitor Distance": competitor_distance,
            "Store Type": store_type,
            "Season": season,
            "Predicted Sales": prediction
        }

        # Prepare data for pie chart
        chart_labels = ["Previous Sales", "Marketing Spend", "Product Price", "Discount", "Competitor Distance"]
        chart_values = [previous_sales, marketing_spend, product_price, discount, competitor_distance]

        return render_template(
            'index.html',
            store_options=store_encoder.classes_,
            season_options=season_encoder.classes_,
            prediction_text=f"Predicted Sales: ₹ {prediction}",
            summary=summary,
            chart_labels=chart_labels,
            chart_values=chart_values
        )

    except Exception as e:
        return render_template(
            'index.html',
            store_options=store_encoder.classes_,
            season_options=season_encoder.classes_,
            prediction_text=f"Error: {str(e)}",
            summary=None,
            chart_labels=[],
            chart_values=[]
        )

if __name__ == '__main__':
    app.run(debug=True)
