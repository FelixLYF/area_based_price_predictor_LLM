import pandas as pd
import plotly.express as px
import dash
from dash import dcc, html

#Load dataset
df = pd.read_csv("2022-2025_crime.csv")

#Data Preprocess
df["Market Status Date"] = pd.to_datetime(df["Market Status Date"], errors="coerce")

df = df.drop_duplicates()

df["Price/Rent"].fillna(df["Price/Rent"].median(), inplace=True)
df.dropna(subset=["Market Status Date", "Address"], inplace=True)

df["Price/Rent"] = pd.to_numeric(df["Price/Rent"], errors="coerce")
df["Year"] = df["Market Status Date"].dt.year

#Dash App
app = dash.Dash(__name__)
app.layout = html.Div([
    html.H1("Property Market Analysis Dashboard"),
    
    dcc.Graph(
        id='price_distribution',
        figure=px.histogram(df, x="Price/Rent", nbins=30, title="Distribution of Property Prices", marginal="box", hover_data=["Price/Rent"])
    ),
    
    dcc.Graph(
        id='avg_price_year',
        figure=px.line(df.groupby("Year")["Price/Rent"].mean().reset_index(), x="Year", y="Price/Rent", title="Average Property Price by Year", markers=True, hover_data=["Year", "Price/Rent"])
    ),
    
    dcc.Graph(
        id='price_trend_property_type',
        figure=px.line(df, x="Year", y="Price/Rent", color="Property Type", title="Houses vs. Units Price Trend Over Time", markers=True, hover_data=["Year", "Price/Rent", "Property Type"])
    ),
    
    dcc.Graph(
        id='sales_per_year',
        figure=px.bar(df[df["Status"] == "SOLD"].groupby("Year")["Address"].count().reset_index(), x="Year", y="Address", title="Number of Properties Sold Per Year", hover_data=["Year", "Address"])
    ),
    
    dcc.Graph(
        id='price_trends_suburb',
        figure=px.line(df[df["Suburb"].isin(df["Suburb"].value_counts().head(5).index)], x="Year", y="Price/Rent", color="Suburb", title="Price Trends in Top 5 Suburbs", markers=True, hover_data=["Year", "Price/Rent", "Suburb"])
    )
])

if __name__ == '__main__':
    app.run_server(debug=True)