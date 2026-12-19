# Product sentiment analysis

Categorises product reviews as positive, neutral and negative and identifies
the key issues raised by customers who express dissatisfaction. Developed
using Python, scikit-learn and Streamlit.

[Live demo](https://review-mood-meter.streamlit.app)

# Screenshot

![Screenshot](review_screenshot.png)

## Problem

Online retailers receive large volumes of customer reviews and cannot check
all of these. This project analyses reviews to automatically recognise their
sentiment and identify key issues in negative reviews.

# Dataset

Flipkart Product Reviews (from Kaggle) – 9,374 reviews relating to 9
products (primarily earphones and headphones) and given a 1-5 star rating.

Sentiment was labelled according to star rating as follows:

| Stars | Label | Reviews |
|---|---|---|
| 4 or 5 | positive | 7,354 |
| 3 | neutral | 622 |
| 1 or 2 | negative | 1,398 |

Around 78% of reviews are positive – so looking at overall accuracy is not
helpful. Instead I analysed each class using precision, recall and F1 score.

# Method

1. Generate sentiment labels from star ratings
2. Divide data into 80% training and 20% test sets (stratified by sentiment)
3. Convert text reviews to numerical form (individual words and two-word combinations) – 19,630 features. Stop words were not removed as words such as ‘not’ are important for analysing sentiment.
4. Train a Logistic Regression model with `class_weight="balanced"` to manage the class imbalance.
5. Identify key issue topics by analysing words and two-word combinations in negative reviews and then clustering them into 9 topics.
6. Store the model using joblib and deploy using Streamlit.

# Test set results (1,875 reviews)

| Class | Precision | Recall | F1 |
|---|---|---|---|
| Negative | 0.79 | 0.84 | 0.81 |
| Neutral | 0.31 | 0.48 | 0.38 |
| Positive | 0.95 | 0.90 | 0.93 |

Overall accuracy = 0.86; macro F1 = 0.71.

As mentioned, negative reviews are recognised well (234 out of 280).
However, neutral (3-star) reviews are most difficult to recognise – frequently
including both positive and negative comments. Most problematic was
labelling 109 positive reviews as neutral – an artefact of the class
weighting.

# Complaint topics

Proportion of the 1,398 negative reviews referring to each topic (one
review may refer to more than one topic).

| Topic | Reviews | Proportion |
|---|---|---|
| Not working/defects | 412 | 29.5% |
| Sound | 411 | 29.4% |
| Mic and calls | 344 | 24.6% |
| Durability (short life) | 303 | 21.7% |
| Comfort/fit | 303 | 21.7% |
| Connectivity | 211 | 15.1% |
| Value for money | 163 | 11.7% |
| Battery | 156 | 11.2% |
| Returns/refunds | 148 | 10.6% |

# Limitations

- Neutral reviews are not recognised well (F1 = 0.38) and mixed reviews – for example, "great sound but terrible battery" – are frequently mis-assigned.
- Sentiment is labelled based on star ratings which do not always correspond with the content of reviews.
- Topics are recognised by searching for keywords. For example, both ‘earphone’ and ‘hear’ will match the keyword ‘ear’, and so counts can be over-estimated. Least reliable is the ‘comfort/fit’ topic.
- The model was trained using data from just one website and for predominantly one product category – so may not work for other products. Only English is supported.
- [Add one example of where the model failed – if applicable.]

# Improvements

- Use full words to recognise topics (or employ topic modelling methods such as LDA or BERTopic). Combine neutral with the other two classes, or use a transformer model (such as DistilBERT) and compare results.
- Use cross-validation and optimise model parameters.
- Try using reviews from different products and websites.

# How to use

```
pip install -r requirements.txt
streamlit run app.py
```

# Files

- `sentiment_analyzer.ipynb` – data analysis, model training and testing and topic recognition.
- `app.py` – web interface.
- `sentiment_model.pkl` and `sentiment_vectorizer.pkl` – model and vectoriser.
- `theme_counts.csv` – table of topics used to produce the topic chart.
- `flipkart_reviews_dataset.csv` – data set.
