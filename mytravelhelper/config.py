"""Central configuration: model names and label sets used by MyTravelHelper."""

# --- Hugging Face models (all free, run locally on CPU) -------------------
SENTIMENT_MODEL = "distilbert/distilbert-base-uncased-finetuned-sst-2-english"
ABSA_MODEL = "yangheng/deberta-v3-base-absa-v1.1"
ZERO_SHOT_MODEL = "MoritzLaurer/deberta-v3-base-zeroshot-v2.0"
NER_MODEL = "dslim/bert-base-NER"

ALL_MODELS = {
    "sentiment": SENTIMENT_MODEL,
    "absa": ABSA_MODEL,
    "zero_shot": ZERO_SHOT_MODEL,
    "ner": NER_MODEL,
}

# --- Aspect-based sentiment ------------------------------------------------
# Aspect name -> keywords that signal the aspect is mentioned in a sentence.
ASPECT_KEYWORDS = {
    "price": [
        "price", "prices", "priced", "overpriced", "expensive", "cheap",
        "cost", "costs", "value", "money", "affordable", "budget", "fee",
        "fees", "rate", "rates", "pricey",
    ],
    "service": [
        "service", "staff", "reception", "receptionist", "manager", "waiter",
        "waitress", "employee", "employees", "host", "check-in", "checkin",
        "check-out", "helpful", "friendly", "rude", "concierge", "guide",
    ],
    "rooms": [
        "room", "rooms", "bed", "beds", "bathroom", "shower", "suite",
        "balcony", "view", "pillow", "pillows", "air conditioning", "ac",
        "towel", "towels", "noisy", "quiet",
    ],
    "food": [
        "food", "breakfast", "lunch", "dinner", "meal", "meals", "buffet",
        "restaurant", "dish", "dishes", "coffee", "menu", "drinks", "taste",
        "delicious", "tasty", "seafood",
    ],
    "location": [
        "location", "located", "beach", "center", "centre", "downtown",
        "airport", "walking distance", "nearby", "near", "far",
    ],
    "cleanliness": [
        "clean", "dirty", "cleanliness", "hygiene", "dust", "dusty",
        "smell", "smelly", "stain", "stains", "spotless", "cockroach",
    ],
}

# --- Intent classification (zero-shot) -------------------------------------
INTENT_LABELS = [
    "book a hotel",
    "book a flight",
    "find a restaurant",
    "find tourist attractions",
    "check the weather",
    "plan a trip itinerary",
    "ask about prices",
    "cancel or change a booking",
]
INTENT_TEMPLATE = "The user wants to {}."

# --- Topic detection (zero-shot, multi-label) ------------------------------
TOPIC_LABELS = [
    "accommodation",
    "food and dining",
    "transportation",
    "staff and service",
    "price and value",
    "location",
    "cleanliness",
    "activities and attractions",
    "weather",
    "safety",
]
TOPIC_TEMPLATE = "This review talks about {}."
TOPIC_THRESHOLD = 0.5
