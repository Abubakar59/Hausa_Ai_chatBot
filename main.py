import json
import os
import re
import random
from datetime import datetime
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

app = FastAPI(
    title="Hausa Customer Support E-Commerce Chatbot API",
    version="7.0.0",
    description="Intent classification trained on Order Tracking, Product Inquiry, Payment Verification, Return Policies, and Account Registration."
)

# Enable CORS for frontend requests
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
JSON_PATH = os.path.join(BASE_DIR, "hausa_intents.json")

# Load intents dataset
with open(JSON_PATH, "r", encoding="utf-8") as file:
    data = json.load(file)

# Catalog Knowledge Base
PRODUCT_CATALOG = {
    "phones": [
        {"name": "Tecno Camon 20", "price": 145000},
        {"name": "Infinix Note 30", "price": 160000},
        {"name": "Samsung Galaxy M14", "price": 185000}
    ],
    "electronics": [
        {"name": "Wireless Bluetooth Headset", "price": 18000},
        {"name": "Portable Music Box Speaker", "price": 25000},
        {"name": "Fast Charger Cable", "price": 4500}
    ],
    "men_fashion": [
        {"name": "Kayan Shadda Maza (Quality Shadda)", "price": 35000},
        {"name": "Jacket din Zangon Vibe", "price": 22000},
        {"name": "Rigar Kaftan", "price": 28000}
    ],
    "women_fashion": [
        {"name": "Doguwar Riga (Abaya)", "price": 30000},
        {"name": "Zane da Mayafi (Atamfa Set)", "price": 18000},
        {"name": "Handbag din Mata", "price": 15000}
    ]
}

ACTIVE_ORDERS = {}
REGISTERED_USERS = {}


def clean_text(text: str) -> str:
    text = text.lower()
    text = re.sub(r'[^\w\s]', '', text)
    return text.strip()


patterns = []
tags = []

for intent in data["intents"]:
    for pattern in intent["patterns"]:
        patterns.append(clean_text(pattern))
        tags.append(intent["tag"])

# Train Intent Classification Model
vectorizer = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)
X = vectorizer.fit_transform(patterns)


class CartItem(BaseModel):
    name: str
    price: float


class CheckoutRequest(BaseModel):
    user_name: str
    city: str
    address: str
    items: list[CartItem]


class AccountRequest(BaseModel):
    full_name: str
    phone: str
    email: str


class PaymentVerifyRequest(BaseModel):
    order_id: str
    transaction_ref: str


class UserQuery(BaseModel):
    message: str
    user_name: str | None = None


@app.get("/")
def read_root():
    return {"status": "Online", "system": "Hausa Customer Support NLP Chatbot API"}


@app.post("/api/register")
def register_account(req: AccountRequest):
    user_id = f"USR-{random.randint(1000, 9999)}"
    REGISTERED_USERS[user_id] = {
        "full_name": req.full_name,
        "phone": req.phone,
        "email": req.email,
        "created_at": datetime.now().strftime("%Y-%m-%d %H:%M")
    }
    return {
        "user_id": user_id,
        "reply": f"✅ **An kammala rijista da nasara!**\n\n🆔 **Lambar Asabu (User ID):** `{user_id}`\n👤 **Suna:** {req.full_name}\n📞 **Lamba:** {req.phone}\n📧 **Email:** {req.email}"
    }


@app.post("/api/verify-payment")
def verify_payment(req: PaymentVerifyRequest):
    if req.order_id in ACTIVE_ORDERS:
        ACTIVE_ORDERS[req.order_id]["status"] = "An Tabbatar da Biyan Kudi (Payment Verified)"
        return {
            "status": "success",
            "reply": f"✅ **Tabbatar da Biyan Kudi:** An tabbatar da biyan kudi don Odar **#{req.order_id}** (Ref: `{req.transaction_ref}`). Za a tura kayanku nan ba da dadewa ba!"
        }
    return {
        "status": "not_found",
        "reply": f"⚠️ Ban sami odar **#{req.order_id}** ba. Da fatan za a duba lambar odar ku."
    }


@app.post("/api/checkout")
def process_checkout(req: CheckoutRequest):
    order_id = str(random.randint(10000, 99999))
    is_maiduguri = "maiduguri" in req.city.lower()

    if is_maiduguri:
        delivery_time = "Ciki har'a tsawon sa'o'i 12 (Within 12 hours)"
    else:
        delivery_time = "Kwana 2 zuwa 3 (2 - 3 Days)"

    total_amount = sum(item.price for item in req.items)

    ACTIVE_ORDERS[order_id] = {
        "user_name": req.user_name,
        "city": req.city,
        "address": req.address,
        "items": [item.name for item in req.items],
        "total": total_amount,
        "status": "An karbi oda - Ana jiran tabbatar da biya (Pending Payment Verification)",
        "delivery_time": delivery_time,
        "created_at": datetime.now().strftime("%Y-%m-%d %H:%M")
    }

    reply_msg = (
        f"🎉 **Tabbatar da Oda (Order Placed Successfully)!**\n\n"
        f"📦 **Lambar Oda (Order ID):** `#{order_id}`\n"
        f"👤 **Mai Siya:** {req.user_name}\n"
        f"📍 **Wuri:** {req.city.title()} ({req.address})\n"
        f"⏱️ **Lokacin Isarwa:** {delivery_time}\n"
        f"💰 **Jimillar Kudi:** ₦{total_amount:,.2f}\n\n"
        f"💡 *Domin bin sawun odarki/ka:* Rubuta **Track #{order_id}**\n"
        f"💳 *Domin tabbatar da biyan kudi:* Rubuta **Verify #{order_id}**"
    )

    return {"order_id": order_id, "reply": reply_msg, "delivery_time": delivery_time}


@app.post("/api/chat")
def get_bot_response(query: UserQuery):
    user_raw = query.message
    user_name = query.user_name if query.user_name else "Maikai"
    cleaned_input = clean_text(user_raw)

    # Order ID extraction
    order_id_match = re.search(r'\b\d{5}\b', user_raw)
    extracted_order_id = order_id_match.group(0) if order_id_match else None

    # Intent: Order Tracking
    if ("track" in cleaned_input or "duba" in cleaned_input or "ina" in cleaned_input) and extracted_order_id:
        if extracted_order_id in ACTIVE_ORDERS:
            order_info = ACTIVE_ORDERS[extracted_order_id]
            return {
                "reply": (
                    f"🔍 **Bayanin Odar #{extracted_order_id}:**\n\n"
                    f"📌 **Matsayi (Status):** {order_info['status']}\n"
                    f"📍 **Wurin Isarwa:** {order_info['city']} - {order_info['address']}\n"
                    f"⏱️ **Kimanin Lokaci:** {order_info['delivery_time']}\n"
                    f"📦 **Kaya:** {', '.join(order_info['items'])}"
                ),
                "intent": "order_tracking",
                "action": "CONTINUE"
            }
        else:
            return {
                "reply": f"Yi hakuri {user_name}, ban sami odar lamba **#{extracted_order_id}** a tsarinmu ba.",
                "intent": "order_tracking",
                "action": "CONTINUE"
            }

    # Catalog queries
    for cat_key, products in PRODUCT_CATALOG.items():
        if cat_key in cleaned_input or cat_key.replace("_", " ") in cleaned_input:
            return {
                "reply": f"{user_name}, ga jerin kayan **{cat_key.replace('_', ' ').title()}** da muna da su:",
                "intent": f"catalog_{cat_key}",
                "catalog": products,
                "action": "SHOW_PRODUCTS"
            }

    # Intent Classification Engine
    user_vec = vectorizer.transform([cleaned_input])
    similarities = cosine_similarity(user_vec, X)

    max_sim_idx = similarities.argmax()
    max_score = similarities[0][max_sim_idx]

    if max_score >= 0.18:
        matched_tag = tags[max_sim_idx]

        if matched_tag == "return_policy":
            return {
                "reply": (
                    f"Sannu {user_name}, **Tsarin Maida Kaya da Korafi (Return & Refund Policy):**\n\n"
                    f"1. **Idan kaya sun lalace (Broken/Damaged):** Muna sauya kaya a cikin kwana 7 kyauta.\n"
                    f"2. **Korafi:** Aiko da hoton kayan tare da Order ID dinku.\n"
                    f"3. **Lamba:** Tuntube mu a **0800-123-4567**."
                ),
                "intent": matched_tag,
                "action": "CONTINUE"
            }

        if matched_tag == "payment_verification":
            return {
                "reply": f"Sannu {user_name}, domin **Tabbatar da Biyan Kudi (Payment Verification)**, tura mana *Order ID* da *Transaction Reference* dinka ko rasit din biya.",
                "intent": matched_tag,
                "action": "CONTINUE"
            }

        if matched_tag == "account_registration":
            return {
                "reply": f"Sannu {user_name}, za ka iya amfani da maballin **Rijistar Asabu (Register Account)** a kasa don bude sabon asabu.",
                "intent": matched_tag,
                "action": "SHOW_REGISTRATION"
            }

        for intent in data["intents"]:
            if intent["tag"] == matched_tag:
                response_text = random.choice(intent["responses"])
                return {
                    "reply": f"{user_name}, {response_text}",
                    "intent": matched_tag,
                    "action": "CONTINUE"
                }

    fallback = (
        f"Yi hakuri {user_name}, ban fahimci bukatarku ba. "
        f"Zan iya taimaka muku wajen: **Order Tracking**, **Product Inquiry**, **Payment Verification**, **Return Policy**, da **Account Registration**."
    )
    return {
        "reply": fallback,
        "intent": "fallback",
        "action": "CONTINUE"
    }