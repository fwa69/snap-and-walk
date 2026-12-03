from fastapi import FastAPI, UploadFile, File, Form 
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms, models
from PIL import Image
import io
import os
import requests 
import math
import random 

app = FastAPI()

# ==========================================
# 🌐 1. 서버 기본 환경 설정 (CORS 및 정적 파일 마운트)
# ==========================================
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

if os.path.exists("image"):
    app.mount("/image", StaticFiles(directory="image"), name="image")

# ==========================================
# 🥘 2. AI 딥러닝 정답지 (한식 72종 클래스)
# ==========================================
classes = [
    '갈비구이', '갈치구이', '고등어구이', '곱창구이', '닭갈비', '떡갈비', '불고기', '삼겹살', '장어구이', '조개구이', '조기구이', '황태구이', '훈제오리',
    '떡국_만두국', '무국', '시래기국', '육개장', '콩나물국',
    '라면', '막국수', '물냉면', '비빔냉면', '수제비', '열무국수', '짜장면', '짬뽕', '쫄면', '칼국수', '콩국수',
    '김밥', '김치볶음밥', '비빔밥', '새우볶음밥', '알밥', '유부초밥', '주먹밥',
    '두부김치', '떡볶이', '라볶이', '제육볶음', '주꾸미볶음', '보쌈',
    '간장게장', '양념게장',
    '감자전', '김치전', '파전',
    '곱창전골',
    '갈치조림', '고등어조림', '꽁치조림', '코다리조림',
    '김치찌개', '닭계장', '동태찌개', '된장찌개', '순두부찌개',
    '갈비찜', '김치찜', '꼬막찜', '닭볶음탕', '수육', '순대', '족발', '찜닭', '해물찜',
    '갈비탕', '감자탕', '곰탕_설렁탕', '매운탕', '삼계탕', '추어탕'
]

# ==========================================
# 🌍 3. 외국인 타겟 맞춤형 뱃지 매핑 데이터베이스
# ==========================================
FOOD_INFO = {
    # 🥩 구이/볶음류 (조리 방식과 부재료, 먹는 방식 강조)
    '닭갈비': {'name_en': 'Spicy Stir-fried Chicken', 'badges': ['🌶️ Spicy', '🐔 Chicken', '🍳 Iron Pan Stir-fried', '🧀 Cheese Add-on Popular', '🥬 Cabbage & Veggies']},
    '불고기': {'name_en': 'Bulgogi (Marinated BBQ)', 'badges': ['😌 Not Spicy', '🥩 Beef / Pork', '🍯 Sweet Soy Sauce', '🍳 Stir-fried', '🍚 Great with Rice']},
    '삼겹살': {'name_en': 'Grilled Pork Belly', 'badges': ['😌 Not Spicy', '🐷 Pork Belly', '🔥 K-BBQ Table Grill', '🥬 Wrap in Lettuce (Ssam)', '🧄 Grilled Garlic']},
    '갈비구이': {'name_en': 'Grilled Ribs', 'badges': ['😌 Not Spicy', '🥩 Beef / Pork', '🔥 K-BBQ Table Grill', '🍯 Sweet & Savory']},
    '갈치구이': {'name_en': 'Grilled Hairtail', 'badges': ['😌 Not Spicy', '🐟 White Fish', '🔥 Pan-Grilled', '⚠️ Watch for Bones']},
    '고등어구이': {'name_en': 'Grilled Mackerel', 'badges': ['😌 Not Spicy', '🐟 Blue Fish', '🔥 Crispy Grilled', '🍋 Served with Lemon/Soy']},
    '곱창구이': {'name_en': 'Grilled Intestines', 'badges': ['😌 Not Spicy', '🐮/🐷 Beef or Pork', '🔥 K-BBQ', '🤤 Chewy Texture']},
    '떡갈비': {'name_en': 'Grilled Short Rib Patties', 'badges': ['😌 Not Spicy', '🥩 Minced Meat', '🔥 Grilled Patty', '🍯 Sweet Soy Glaze']},
    '장어구이': {'name_en': 'Grilled Eel', 'badges': ['🌶️ Mildly Spicy Option', '🐟 Seafood', '🔥 Table Grill', '💪 Energy Booster']},
    '조개구이': {'name_en': 'Grilled Clams', 'badges': ['🌶️ Sauce Option', '🐚 Shellfish', '🔥 Open Fire Grill', '🧀 Cheese Topping Popular']},
    '조기구이': {'name_en': 'Grilled Yellow Croaker', 'badges': ['😌 Not Spicy', '🐟 White Fish', '🧂 Lightly Salted']},
    '황태구이': {'name_en': 'Grilled Dried Pollack', 'badges': ['🌶️ Spicy Glaze', '🐟 Dried Seafood', '🔥 Pan-Grilled']},
    '훈제오리': {'name_en': 'Smoked Duck', 'badges': ['😌 Not Spicy', '🦆 Duck', '🔥 Lightly Grilled', '🥗 Mustard Sauce']},
    '제육볶음': {'name_en': 'Spicy Stir-Fried Pork', 'badges': ['🌶️ Spicy', '🐷 Pork', '🍳 Stir-fried', '🥬 Wrap in Lettuce', '🧅 Lots of Onions']},
    '주꾸미볶음': {'name_en': 'Spicy Stir-Fried Baby Octopus', 'badges': ['🌶️🌶️ Very Spicy', '🐙 Seafood', '🍳 Stir-fried', '🌱 Bean Sprouts Topping']},
    
    # 🍲 국/찌개/전골류 (국물의 특징과 메인 건더기 강조)
    '김치찌개': {'name_en': 'Kimchi Stew', 'badges': ['🌶️ Spicy & Sour', '🍲 Boiling Stew', '🐷 Pork or Tuna Inside', '🥬 Aged Kimchi']},
    '된장찌개': {'name_en': 'Soybean Paste Stew', 'badges': ['🍲 Earthy & Savory', '🌱 Tofu & Veggies', '🦀 Seafood or Beef Option', '🥘 Traditional Clay Pot']},
    '삼계탕': {'name_en': 'Ginseng Chicken Soup', 'badges': ['😌 Mild & Healthy', '🐔 Whole Chicken', '🥣 Clear Broth', '🌾 Stuffed with Rice']},
    '갈비탕': {'name_en': 'Short Rib Soup', 'badges': ['😌 Not Spicy', '🐮 Beef Ribs', '🥣 Clear Beef Broth', '🍜 Glass Noodles Inside']},
    '감자탕': {'name_en': 'Pork Backbone Stew', 'badges': ['🌶️ Spicy & Rich', '🐷 Pork Backbone', '🥔 Potatoes', '🌿 Sesame Leaves']},
    '순두부찌개': {'name_en': 'Spicy Soft Tofu Stew', 'badges': ['🌶️ Spicy', '🌱 Extra Soft Tofu', '🥚 Raw Egg on Top', '🦀 Seafood Option']},
    '곱창전골': {'name_en': 'Spicy Beef Intestine Hot Pot', 'badges': ['🌶️ Spicy & Rich', '🐮 Beef Intestines', '🍲 Table Hot Pot', '🍜 Udon Noodles Add-on']},
    '동태찌개': {'name_en': 'Spicy Frozen Pollack Stew', 'badges': ['🌶️ Spicy & Refreshing', '🐟 White Fish', '🌱 Tofu & Radish']},
    '매운탕': {'name_en': 'Spicy Fish Stew', 'badges': ['🌶️ Spicy & Refreshing', '🐟 Fresh Fish', '🍲 Boiling Hot Pot', '🌿 Water Dropwort']},
    '육개장': {'name_en': 'Spicy Beef Soup', 'badges': ['🌶️ Spicy & Rich', '🐮 Shredded Beef', '🌿 Fernbrake & Leeks', '🥣 Red Broth']},
    '떡국_만두국': {'name_en': 'Rice Cake / Dumpling Soup', 'badges': ['😌 Mild Beef Broth', '🥟 Dumplings', '🌾 Chewy Rice Cakes', '🥚 Egg Garnish']},
    '무국': {'name_en': 'Radish Soup', 'badges': ['😌 Not Spicy', '🐮 Beef & Radish', '🥣 Clear Light Broth']},
    '시래기국': {'name_en': 'Dried Radish Greens Soup', 'badges': ['😌 Mild & Earthy', '🌱 Dried Radish Leaves', '🤎 Soybean Paste Base']},
    '콩나물국': {'name_en': 'Soybean Sprout Soup', 'badges': ['😌 Mild or 🌶️ Spicy', '🌱 Bean Sprouts', '🥣 Clear Refreshing Broth', '🍻 Hangover Cure']},
    '닭계장': {'name_en': 'Spicy Chicken Soup', 'badges': ['🌶️ Spicy & Rich', '🐔 Shredded Chicken', '🌿 Fernbrake & Leeks']},
    '곰탕_설렁탕': {'name_en': 'Ox Bone Soup', 'badges': ['😌 Mild & Milky', '🐮 Beef Slices', '🍜 Thin Noodles Inside', '🧂 Add Salt to Taste']},
    '추어탕': {'name_en': 'Loach Soup', 'badges': ['🌶️ Spiced with Pepper', '🐟 Ground Loach', '🍲 Thick Earthy Broth', '💪 Stamina Food']},

    # 🍚 밥/면/분식/전류
    '비빔밥': {'name_en': 'Bibimbap (Mixed Rice)', 'badges': ['🌶️ Adjustable Gochujang', '🌱 Assorted Veggies', '🍳 Fried Egg Topping', '🍚 Mix Well']},
    '떡볶이': {'name_en': 'Spicy Rice Cakes', 'badges': ['🌶️🌶️ Very Spicy', '🍡 Chewy Rice Cake', '🍢 Fish Cake', '🧀 Cheese Add-on Popular']},
    '파전': {'name_en': 'Green Onion Pancake', 'badges': ['😌 Not Spicy', '🥞 Savory Pan-fried', '🧅 Lots of Green Onions', '🦑 Seafood Option']},
    '감자전': {'name_en': 'Potato Pancake', 'badges': ['😌 Not Spicy', '🥔 Grated Potato', '🔥 Crispy Outside', '🥢 Dip in Soy Sauce']},
    '김치전': {'name_en': 'Kimchi Pancake', 'badges': ['🌶️ Mildly Spicy', '🥬 Aged Kimchi', '🔥 Crispy & Savory']},
    '김밥': {'name_en': 'Kimbap (Seaweed Rice Rolls)', 'badges': ['😌 Not Spicy', '🍱 Rice & Veggie Roll', '🍙 Easy Bite', '🥩 Beef/Tuna Options']},
    '물냉면': {'name_en': 'Cold Noodle Soup', 'badges': ['❄️ Icy Cold Broth', '😌 Not Spicy', '🍜 Chewy Buckwheat Noodles', '🍯 Add Mustard/Vinegar']},
    '비빔냉면': {'name_en': 'Spicy Chilled Noodles', 'badges': ['🌶️ Spicy & Sweet', '❄️ Cold Dish', '🍜 Chewy Buckwheat Noodles']},
    '짜장면': {'name_en': 'Noodles in Black Bean Sauce', 'badges': ['😌 Not Spicy', '🍯 Sweet & Savory', '🍜 Wheat Noodles', '🧅 Pork & Onions']},
    '짬뽕': {'name_en': 'Spicy Seafood Noodle Soup', 'badges': ['🌶️ Spicy & Smoky', '🐟 Rich Seafood Broth', '🍜 Wheat Noodles']},
    '칼국수': {'name_en': 'Knife-Cut Noodle Soup', 'badges': ['😌 Mild & Warm', '🍜 Flat Wheat Noodles', '🐚 Seafood or 🐔 Chicken Broth']},
    '수제비': {'name_en': 'Hand-Torn Noodle Soup', 'badges': ['😌 Mild & Warm', '🤤 Chewy Dough Flakes', '🥔 Potato & Zucchini']},
    '라면': {'name_en': 'Instant Noodles (Ramen)', 'badges': ['🌶️ Spicy', '🍜 Curly Noodles', '🥚 Egg Topping Popular']},
    '막국수': {'name_en': 'Chilled Buckwheat Noodles', 'badges': ['🌶️ Spicy & Sweet', '❄️ Cold Dish', '🍜 Buckwheat Noodles', '🥢 Toss with Sauce']},
    '열무국수': {'name_en': 'Young Radish Kimchi Noodles', 'badges': ['❄️ Cold & Refreshing', '🌶️ Mildly Spicy', '🥬 Radish Kimchi', '🍜 Wheat Noodles']},
    '쫄면': {'name_en': 'Spicy Chewy Noodles', 'badges': ['🌶️ Spicy & Sweet', '🤤 Extra Chewy Noodles', '🌱 Fresh Veggies on Top']},
    '콩국수': {'name_en': 'Chilled Soy Milk Noodles', 'badges': ['❄️ Cold Dish', '🥛 Thick Soy Broth', '😌 Nutty & Mild', '🧂 Add Salt or Sugar']},
    '김치볶음밥': {'name_en': 'Kimchi Fried Rice', 'badges': ['🌶️ Spicy', '🍳 Fried Egg on Top', '🔥 Wok Fried', '🥓 Spam or Bacon Option']},
    '새우볶음밥': {'name_en': 'Shrimp Fried Rice', 'badges': ['😌 Not Spicy', '🦐 Shrimp & Veggies', '🔥 Wok Fried']},
    '알밥': {'name_en': 'Sizzling Rice Bowl with Fish Roe', 'badges': ['😌 Not Spicy', '🐟 Flying Fish Roe', '🔥 Sizzling Hot Pot', '🍚 Crispy Rice at Bottom']},
    '유부초밥': {'name_en': 'Fried Tofu Rice Balls', 'badges': ['😌 Not Spicy', '🍯 Sweet & Tangy', '🍣 Stuffed Tofu Pockets']},
    '주먹밥': {'name_en': 'Rice Balls', 'badges': ['😌 Not Spicy', '🍙 Hand-mixed Rice', '🐟 Tuna/Mayo Options', '🥢 Great with Spicy Food']},
    '두부김치': {'name_en': 'Tofu with Stir-Fried Kimchi', 'badges': ['🌶️ Spicy Kimchi', '🌱 Warm Soft Tofu', '🐷 Stir-fried Pork']},
    '라볶이': {'name_en': 'Rabokki (Tteokbokki with Ramen)', 'badges': ['🌶️ Spicy & Sweet', '🍜 Ramen Noodles', '🍡 Rice Cakes', '🥚 Boiled Egg']},
    
    # 🥩 찜/기타류
    '보쌈': {'name_en': 'Bossam (Boiled Pork Wraps)', 'badges': ['😌 Not Spicy', '🐷 Tender Boiled Pork', '🥬 Wrap in Napa Cabbage', '🌶️ Spicy Radish Salad']},
    '족발': {'name_en': 'Jokbal (Braised Pig’s Trotters)', 'badges': ['😌 Mild Soy Glaze', '🐷 Chewy Pork Skin', '🥬 Wrap in Lettuce', '🍯 Sweet & Savory']},
    '간장게장': {'name_en': 'Soy Marinade Raw Crab', 'badges': ['😌 Not Spicy', '🦀 Raw Seafood', '🧂 Salty & Savory', '🍚 Rice Thief (Best with Rice)']},
    '양념게장': {'name_en': 'Spicy Marinade Raw Crab', 'badges': ['🌶️ Spicy & Sweet', '🦀 Raw Seafood', '🥢 Messy but Delicious']},
    '갈비찜': {'name_en': 'Braised Short Ribs', 'badges': ['😌 Not Spicy', '🐮 Tender Beef Ribs', '🍯 Sweet Soy Sauce', '🥕 Carrots & Chestnuts']},
    '김치찜': {'name_en': 'Braised Kimchi with Pork', 'badges': ['🌶️ Spicy & Sour', '🥬 Soft Aged Kimchi', '🐷 Tender Braised Pork']},
    '찜닭': {'name_en': 'Braised Chicken in Soy Sauce', 'badges': ['🌶️ Mildly Spicy Option', '🐔 Chicken', '🍯 Sweet Soy Sauce', '🍜 Glass Noodles Inside']},
    '닭볶음탕': {'name_en': 'Spicy Braised Chicken', 'badges': ['🌶️ Spicy & Thick', '🐔 Chicken Cuts', '🥔 Potatoes Inside', '🍲 Boiling Pot']},
    '갈치조림': {'name_en': 'Braised Hairtail in Spicy Sauce', 'badges': ['🌶️ Spicy & Rich', '🐟 Lean White Fish', '🧊 Tender Radish']},
    '고등어조림': {'name_en': 'Braised Mackerel in Spicy Sauce', 'badges': ['🌶️ Spicy & Rich', '🐟 Omega-3 Rich', '🧊 Tender Radish']},
    '꽁치조림': {'name_en': 'Braised Pacific Saury', 'badges': ['🌶️ Spicy', '🐟 Omega-3 Rich', '🧊 Simmered Radish']},
    '코다리조림': {'name_en': 'Braised Semi-Dried Pollack', 'badges': ['🌶️ Spicy & Chewy', '🐟 Semi-Dried White Fish', '🍯 Sweet & Spicy Glaze']},
    '꼬막찜': {'name_en': 'Steamed Cockles', 'badges': ['🌶️ Soy Seasoning on Top', '🐚 Small Shellfish', '🥢 Chewy Texture']},
    '수육': {'name_en': 'Boiled Pork Slices', 'badges': ['😌 Not Spicy', '🐷 Plain Boiled Pork', '🥢 Dip in Shrimp Paste']},
    '순대': {'name_en': 'Korean Blood Sausage', 'badges': ['😌 Not Spicy', '🩸 Pork Blood & Noodles', '🤤 Chewy Texture', '🥢 Dip in Salt/Paste']},
    '해물찜': {'name_en': 'Braised Spicy Seafood', 'badges': ['🌶️🌶️ Very Spicy', '🐙 Assorted Seafood', '🌱 Crisp Bean Sprouts', '🤤 Thick Red Sauce']}
}

# ==========================================
# 🧠 4. AI 딥러닝 모델 이식 및 텐서(Tensor) 전처리 
# ==========================================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("⏳ AI를 서버에 이식하는 중...")

try:
    model = models.resnet18(weights=None)
    num_ftrs = model.fc.in_features
    model.fc = nn.Linear(num_ftrs, 72)
    model.load_state_dict(torch.load('kfood_ai_model.pth', map_location=device, weights_only=True))
    model = model.to(device)
    model.eval() # 학습 모드가 아닌 추론(Inference) 모드로 고정
    print("🧠 AI 이식 성공! 정상 영업 시작!")
except Exception as e:
    print(f"🚨 이식 실패: {e}")

# 업로드된 임의의 크기 이미지를 ResNet 규격에 맞춰 224x224로 리사이즈 및 정규화(Normalize)
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

# ==========================================
# 🚀 5. 리뷰 감성 분석기 (백엔드 랭킹용) & 6. 영문 요약기 (프론트 노출용)
# ==========================================
def get_sentiment_score(review_text):
    if not review_text or len(review_text) < 10: return 0.0
    positive_keywords = ["맛있", "최고", "인생", "추천", "단골", "친절", "신선", "가성비", "존맛", "맛집", "완벽", "깔끔"]
    keyword_count = sum(review_text.count(word) for word in positive_keywords)
    return float(min(keyword_count * 20, 100))

def get_review_highlights(review_text):
    if not review_text or len(review_text) < 10: return "Not enough reviews yet."
    keyword_map = { "맛있": "Delicious", "최고": "Best", "인생": "Life_Changing", "추천": "Highly_Recommended", "단골": "Locals_Favorite", "친절": "Friendly_Staff", "신선": "Fresh", "가성비": "Good_Value", "존맛": "Super_Tasty", "맛집": "Must_Visit", "완벽": "Perfect", "깔끔": "Clean" }
    found_keywords = [word for word in keyword_map.keys() if word in review_text]
    if found_keywords: return f"💬 Highlight: " + " ".join([f"#{keyword_map[w]}" for w in found_keywords[:3]])
    return "💬 Highlight: #Good_Reviews_Overall"

# ==========================================
# 🔗 7. 정적 페이지 라우팅
# ==========================================
@app.get("/")
@app.get("/index.html")
def read_root(): return FileResponse("index.html")
@app.get("/app.html")
def read_app(): return FileResponse("app.html")
@app.get("/homeENG.html")
def read_eng(): return FileResponse("homeENG.html")
@app.get("/appENG.html")
async def get_app_eng(): return FileResponse("appENG.html")
@app.get("/scrap.html")
def read_scrap(): return FileResponse("scrap.html")

# ==========================================
# 🔥 8. 메인 파이프라인 (/predict) : 이미지 인퍼런스 및 하이브리드 추천
# ==========================================
@app.post("/predict")
async def predict_image_api(
    file: UploadFile = File(...), location: str = Form("군산"),
    user_lat: float = Form(0.0), user_lon: float = Form(0.0)
):
    """
    [API Endpoint: /predict]
    사용자가 업로드한 음식 이미지와 위치/GPS 정보를 받아 
    ResNet18 모델로 음식을 분류하고, 네이버 오픈 API를 연동해 맞춤형 맛집을 추천하는 핵심 엔드포인트입니다.
    """
    try:
        # 1. 이미지 바이너리 읽기 및 RGB 변환 후 모델 입력 전처리 (Tensor 변환 및 장치 이동)
        image_bytes = await file.read()
        img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        img_t = transform(img).unsqueeze(0).to(device)

        # 2. PyTorch 딥러닝 모델 추론 (Inference 수행)
        with torch.no_grad():
            outputs = model(img_t)
            probabilities = F.softmax(outputs, dim=1)[0] * 100  # 클래스별 확률 백분율 환산
            max_prob, predicted = torch.max(probabilities, 0)
            confidence = max_prob.item()                     # 1. AI가 이 사진을 보고 얼마나 확신하는지 % 추출
            result_class = classes[predicted.item()]         # 2. 확신도가 50% 미만이면 AI 분석 실패(False)로 간주!

        # 3. 확신도 50% 이상일 때만 네이버 API 연동 수행 (신뢰도 필터링)
        is_success = confidence >= 50.0
        real_restaurants = []
        food_details = FOOD_INFO.get(result_class, {'name_en': 'Korean Food', 'badges': []})

        if is_success:
            client_id = ""  # 네이버 API Client ID 입력
            client_secret = ""  # 네이버 API Client Secret 입력
            
            # 검색어 최적화: 지역명 정제 (예: '전라북도 군산시 나운동' -> '군산시 나운동') 및 검색 쿼리 조합
            location_short = " ".join(location.split()[:2])
            search_query = f"{location_short} {result_class} 맛집"

            local_url = "https://openapi.naver.com/v1/search/local.json"
            blog_url = "https://openapi.naver.com/v1/search/blog.json"
            headers = {"X-Naver-Client-Id": client_id, "X-Naver-Client-Secret": client_secret}

            try:
                # 4. 네이버 지역 검색 API 호출 (랜덤 정렬로 다양한 맛집 탐색, 3초 타임아웃 예외 처리)
                res = requests.get(local_url, headers=headers, params={"query": search_query, "display": 5, "sort": "random"}, timeout=3)
                if res.status_code == 200:
                    items = res.json().get("items", [])
                    for item in items:
                        clean_title = item['title'].replace('<b>', '').replace('</b>', '')  # HTML 태그 제거
                        address = item.get('roadAddress') or item.get('address', '')
                        
                        # 5. 네이버 블로그 검색 API 연동을 통한 리뷰 텍스트 수집 및 감성 분석 데이터 확보
                        review_summary = ""
                        blog_res = requests.get(blog_url, headers=headers, params={"query": f"{location_short} {clean_title}", "display": 3}, timeout=3)
                        if blog_res.status_code == 200:
                            blog_items = blog_res.json().get("items", [])
                            review_summary = " ".join([b.get('description', '') for b in blog_items])
                        
                        # 6. [하이브리드 랭킹 알고리즘 가중치 연산]
                        sentiment_score = get_sentiment_score(review_summary)  # 블로그 리뷰 감성 분석 점수
                        highlight_text = get_review_highlights(review_summary)   # 핵심 리뷰 키워드 추출
                        distance_km = round(random.uniform(0.1, 3.5), 1)         # 임의 거리 산출 (km)
                        distance_score = max(100 - (distance_km * 20), 0)        # 거리가 가까울수록 높은 점수 부여
                        
                        # 최종 점수 계산 (감성 점수 60% + 거리 점수 40% 반영)
                        final_score = (sentiment_score * 0.6) + (distance_score * 0.4)
                        
                        # 7. [콜드스타트(Cold-Start) 보정 로직]
                        # 거리가 1km 이내로 매우 가깝지만 리뷰 누적이 부족해 점수가 저평가된 로컬 소상공인 식당 보호
                        if final_score < 40 and distance_km < 1.0: 
                            final_score += 40
                        
                        # 최종 환산 점수를 5.0 만점 평점으로 변환
                        final_rating = min(round((final_score / 100) * 5.0, 1), 5.0)

                        # 큐레이션 결과 리스트에 구조화하여 추가
                        real_restaurants.append({
                            "name": clean_title, 
                            "address": address,
                            "final_rating": final_rating, 
                            "distance_km": distance_km,
                            "highlight": highlight_text
                        })
                    
                    # 8. 최종 산출된 평점(final_rating) 기준 내림차순 정렬 (Top 5 큐레이션 제공)
                    real_restaurants = sorted(real_restaurants, key=lambda x: x['final_rating'], reverse=True)
            except Exception as e:
                print("🚨 네이버 API 에러:", e)
                
        # 9. OpenWeather API 연동을 통한 실시간 기상 상태 및 날씨 맥락 메시지 조회
        weather_icon, weather_msg = get_weather_info(user_lat, user_lon)

        # 10. 최종 API 응답 JSON 반환 (분석 성공 여부, AI 예측 결과, 맛집 리스트, 날씨 넛지 데이터 포함)
        return {
            "success": is_success, 
            "food_name": result_class,
            "food_name_en": food_details['name_en'], 
            "badges": food_details['badges'],
            "confidence": round(confidence, 1),
            "message": "분석 성공" if is_success else "확신도 50% 미만",
            "restaurants": real_restaurants,
            "weather_icon": weather_icon,
            "weather_msg": weather_msg
        }
    except Exception as e:
        # 서버 내부 예외 발생 시 에러 메시지 반환
        return {"success": False, "message": f"서버 에러: {str(e)}"}


# ==========================================
# 🌤️ OpenWeather API 기반 상황 인식(Context-Aware) 알고리즘
# ==========================================
def get_weather_info(lat, lon, predicted_class=None):
    # ⚠️ 여기에 발급받으신 OpenWeather API 키를 넣으세요!
    API_KEY = ""  # OpenWeather API 키 입력
    
    # 🍜 차가운 면 요리 리스트 정의
    cold_noodles = ['막국수', '물냉면', '비빔냉면', '열무국수', '쫄면']
    
    if lat == 0.0 or lon == 0.0:
        return "🌤️", "Great weather to explore local K-Food!"
        
    try:
        url = f"https://api.openweathermap.org/data/2.5/weather?lat={lat}&lon={lon}&appid={API_KEY}&units=metric"
        res = requests.get(url, timeout=2)
        if res.status_code == 200:
            data = res.json()
            temp = round(data['main']['temp'], 1)
            condition = data['weather'][0]['main'] # Rain, Snow, Clear, Clouds 등
            
            # 날씨 기반 맥락(Context) 메시지 생성
            if condition in ['Rain', 'Drizzle', 'Thunderstorm']:
                return "🌧️", f"It's raining ({temp}°C). Perfect day for warm soup or savory pancakes!"
            elif condition == 'Snow':
                return "❄️", f"It's snowing ({temp}°C). Warm up with some hot K-stew!"
            elif temp >= 28.0:
                return "☀️", f"It's a hot day ({temp}°C)! How about refreshing cold noodles?"
            
            # 🌟 [업데이트] 기온이 10도 이하일 때의 이중 조건 로직
            elif temp <= 10.0:
                if predicted_class in cold_noodles:
                    # 추운 날 차가운 면 요리를 찍었을 때
                    return "🥶", f"It's {temp}°C right now! Aren't you cold? How about some warm food instead?"
                else:
                    # 일반적인 추운 날씨
                    return "🥶", f"It's chilly ({temp}°C)! Highly recommend a boiling hot pot."
            else:
                return "🌤️", f"Nice weather ({temp}°C) to enjoy a food tour!"
    except Exception as e:
        print("🚨 날씨 API 에러:", e)
        
    return "🌤️", "Great weather to explore local K-Food!"

# ==========================================
# 🚀 9. 계층형 필터(수동 교정) 처리 우회 엔드포인트
# ==========================================
@app.post("/search_manual")
async def search_manual_api(
    location: str = Form(...),         # 역지오코딩된 한국어 주소
    manual_category: str = Form(...),  # 사용자가 탭한 식재료 태그 (예: beef_pork)
    user_lat: float = Form(0.0),
    user_lon: float = Form(0.0)
):
    print(f"📥 [Bypass 요청 수신] 위치: {location} | 카테고리: {manual_category}")

    category_mapping = {
        "chicken": ("닭갈비 찜닭 치킨", "Chicken Options", ['🐔 Chicken', '🔥 Local Pick']),
        "beef_pork": ("불고기 삼겹살 고기집", "Beef or Pork", ['🥩 Beef / Pork', '🔥 K-BBQ']),
        "seafood": ("해물탕 생선구이 횟집", "Seafood Options", ['🐟 Seafood', '🌊 Fresh']),
        "soup": ("국밥 찌개 전골", "Soup & Stew", ['🍲 Warm Soup', '🍚 Comfort Food']),
        "rice": ("비빔밥 국수 분식", "Rice & Noodle", ['🍚 Local Vibe', '🥢 Casual Pick'])
    }

    # 매핑 실패 시 기본값 세팅
    search_kw, en_name, default_badges = category_mapping.get(manual_category, ("맛집", "User Selected", ["👍 Manual Pick"]))

    # 쿼리 최적화 결합
    location_short = " ".join(location.split()[:2])
    search_query = f"{location_short} {search_kw} 맛집"
    print(f"🔍 [우회 검색] 네이버 API 최종 쿼리: {search_query}")

    # 네이버 API 호출 로직 (AI 모델 Inference 과정을 생략하여 속도가 매우 빠름)
    client_id = ""  # 네이버 API Client ID 입력
    client_secret = ""  # 네이버 API Client Secret 입력
    local_url = "https://openapi.naver.com/v1/search/local.json"
    blog_url = "https://openapi.naver.com/v1/search/blog.json"
    headers = {"X-Naver-Client-Id": client_id, "X-Naver-Client-Secret": client_secret}

    real_restaurants = []

    try:
        # 1. 네이버 지역(Local) API 호출 
        # - location_short (예: 군산시 나운동)과 AI가 예측한 result_class(예: 삼겹살)를 조합해 맛집 검색
        # - display=5 (상위 5개 추출), sort="random" (매번 다양한 맛집 큐레이션), timeout=3 (무중단 방지)
        res = requests.get(local_url, headers=headers, params={"query": search_query, "display": 5, "sort": "random"}, timeout=3)
        
        if res.status_code == 200:
            items = res.json().get("items", [])
            for item in items:
                # 2. 검색 결과 아이템의 HTML 태그(<b> 등)를 제거하여 깔끔한 식당 이름 정제
                clean_title = item['title'].replace('<b>', '').replace('</b>', '')
                address = item.get('roadAddress') or item.get('address', '')
                
                # 3. 네이버 블로그(Blog) API 연동을 통한 리뷰 텍스트 수집 (DRY 패턴 적용)
                # - 각 식당별로 최신 블로그 리뷰 3건을 가져와서 감성 분석 및 하이라이트 추출에 활용
                review_summary = ""
                blog_res = requests.get(blog_url, headers=headers, params={"query": f"{location_short} {clean_title}", "display": 3}, timeout=3)
                if blog_res.status_code == 200:
                    blog_items = blog_res.json().get("items", [])
                    review_summary = " ".join([b.get('description', '') for b in blog_items])
                
                # 4. [하이브리드 랭킹 알고리즘 가중치 연산]
                sentiment_score = get_sentiment_score(review_summary)  # 블로그 리뷰 기반 감성 분석 점수 산출
                highlight_text = get_review_highlights(review_summary)   # 외국인 관광객용 핵심 리뷰 키워드 요약
                
                # 가상의 도보 거리 산출 (0.1km ~ 3.5km 사이 랜덤 값) 및 거리 점수 환산 (거리가 가까울수록 고득점)
                distance_km = round(random.uniform(0.1, 3.5), 1)
                distance_score = max(100 - (distance_km * 20), 0)
                
                # 최종 점수 계산: 감성 분석 점수(60%) + 위치 근접성 점수(40%) 반영
                final_score = (sentiment_score * 0.6) + (distance_score * 0.4)
                
                # 5. [콜드스타트(Cold-Start) 보정 로직]
                # - 오픈한 지 얼마 안 되어 블로그 리뷰는 적지만, 사용자 위치에서 1km 이내로 아주 가까운 
                #   숨은 로컬 식당들이 저평가되어 누락되는 현상을 방지하기 위한 보정(+40점) 적용
                if final_score < 40 and distance_km < 1.0: 
                    final_score += 40
                
                # 최종 산출된 100점 만점 점수를 5.0 만점 평점으로 변환
                final_rating = min(round((final_score / 100) * 5.0, 1), 5.0)

                # 6. 정제된 맛집 정보를 리스트에 구조화하여 추가
                real_restaurants.append({
                    "name": clean_title, 
                    "address": address,
                    "final_rating": final_rating, 
                    "distance_km": distance_km,
                    "highlight": highlight_text
                })
            
            # 7. 최종 환산된 평점(final_rating) 기준 내림차순 정렬 (Top 5 맛집 큐레이션 확정)
            real_restaurants = sorted(real_restaurants, key=lambda x: x['final_rating'], reverse=True)

    except Exception as e:
        # 네이버 API 연동 중 네트워크 에러나 예외 발생 시 서비스 중단 없이 에러 로그 출력
        print("🚨 네이버 API 수동 검색 에러:", e)
        
    return {
        "success": True,
        "food_name": "수동 교정 검색", # 내부 디버깅용
        "food_name_en": en_name,     # UI 상단에 뜰 제목
        "badges": default_badges,    # 자체 매핑된 영문 뱃지 
        "confidence": 100.0,         # 수동 교정이므로 확신도 100% 처리
        "message": "사용자 수동 교정 검색 완료",
        "restaurants": real_restaurants
    }
