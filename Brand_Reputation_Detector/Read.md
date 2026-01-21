Brand Reputation Risk Detector

A **Streamlit-based analytics dashboard** that analyzes social media posts or customer reviews to detect **brand reputation risks** using sentiment analysis and trend monitoring.

Features

- 📂 CSV file upload support
- 🧹 Text preprocessing using **spaCy**
- 😊 Sentiment analysis using **VADER**
- 📊 Interactive visualizations
- 🚨 Daily brand risk level detection (Low / Medium / High)
- 📈 Sentiment trends over time
- 🏷️ Brand & platform-based filtering
- ⬇️ Downloadable daily risk reports

Dataset Requirements

Your CSV file must contain the following columns:

| Column Name | Description |
|------------|------------|
| `post_id` | Unique ID for each post |
| `text` | Social media post or review content |
| `platform` | Source platform (Twitter, Instagram, Reviews, etc.) |
| `timestamp` | Date/time of post |
| `brand` | Brand name |

Example:
```csv
post_id,text,platform,timestamp,brand
1,"Terrible service experience","Twitter","2024-01-10","BrandX"
