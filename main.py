import pandas as pd
import numpy as np
from textblob import TextBlob
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error
import matplotlib.pyplot as plt

# Generate synthetic review data
np.random.seed(42)
num_reviews = 100
dates = pd.date_range('2023-01-01', periods=num_reviews)
review_texts = [f"This product is {'great' if np.random.rand() > 0.3 else 'terrible'}! I {'love' if np.random.rand() > 0.5 else 'hate'} it." for _ in range(num_reviews)]
sales = np.linspace(100, 500, num_reviews) + np.random.normal(0, 50, num_reviews) # Sales increase over time with some noise

df = pd.DataFrame({'date': dates, 'review_text': review_texts, 'sales': sales})

# Sentiment Analysis
def get_sentiment(text):
    analysis = TextBlob(text)
    return analysis.sentiment.polarity

df['sentiment'] = df['review_text'].apply(get_sentiment)

# Aggregate sentiment over time (e.g., monthly)
df['month'] = df['date'].dt.to_period('M')
monthly_sentiment = df.groupby('month')['sentiment'].mean().reset_index()
monthly_sales = df.groupby('month')['sales'].mean().reset_index()

monthly_data = pd.merge(monthly_sentiment, monthly_sales, on='month')
monthly_data['month'] = monthly_data['month'].dt.to_timestamp()

# Prepare data for modeling
X = monthly_data[['sentiment']].values
y = monthly_data['sales'].values

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train a linear regression model
model = LinearRegression()
model.fit(X_train, y_train)

# Make predictions
y_pred = model.predict(X_test)

# Evaluate the model
mse = mean_squared_error(y_test, y_pred)
print(f"Mean Squared Error: {mse}")

# Visualize the results
plt.figure(figsize=(10, 6))
plt.scatter(X_test, y_test, color='blue', label='Actual')
plt.plot(X_test, y_pred, color='red', linewidth=2, label='Predicted')
plt.xlabel('Sentiment')
plt.ylabel('Sales')
plt.title('Sentiment vs. Sales Prediction')
plt.legend()
plt.show()

# Time series plot of actual vs predicted sales (using all data for simplicity)
all_predictions = model.predict(X)
plt.figure(figsize=(12, 6))
plt.plot(monthly_data['month'], y, label='Actual Sales', marker='o')
plt.plot(monthly_data['month'], all_predictions, label='Predicted Sales', marker='x')
plt.xlabel('Month')
plt.ylabel('Sales')
plt.title('Time Series: Actual vs. Predicted Sales')
plt.legend()
plt.grid(True)
plt.show()