# Snap & Walk (K-Food AI Recommendation)

음식 사진 인식과 사용자 위치·상황 정보를 결합해 외국인 여행객에게 한식 메뉴 정보와 주변 식당을 추천하는 웹 서비스입니다.

---

## 💡 기획 의도 및 UX 해결 포인트
* **외국인 타겟 메뉴·식단 정보 제공:** 한식 72종 분류 결과에 영문 메뉴명과 맵기·조리 방식·식재료 특성을 담은 영문 뱃지(`FOOD_INFO`)를 함께 제공하여 외국인 사용자의 메뉴 이해도와 선택 부담을 낮췄습니다.
* **No-Typing 위치 탐색:** 한국어 지명 입력이 어려운 상황을 고려해 GPS 현재 위치 이동과 주요 관광지 핫스팟 드롭다운 선택으로 지도 중심 좌표를 바로 옮길 수 있게 구성했습니다.
* **하이브리드 식당 추천 & 콜드스타트 보정:** 네이버 지역/블로그 검색 결과를 바탕으로 블로그 리뷰 감성 점수(60%)와 거리 점수(40%)를 반영해 정렬하며, 리뷰가 적은 인근 소상공인 식당이 과도하게 밀리지 않도록 거리 1km 미만 보정 로직을 적용했습니다.
* **날씨 기반 상황 인식 안내:** OpenWeather API를 연동해 현재 기온 및 날씨 상태에 따른 한식 추천 안내 메시지를 제공합니다.
* **AI 오분류 대비 계층형 수동 교정:** AI 인식이 원하는 메뉴와 다를 경우 대분류(`Meat`, `Seafood`, `Soup/Stew`, `Rice/Noodle`) 및 `Meat` 선택 시 세부 분류(`Chicken`, `Beef/Pork`) 태그로 `/search_manual` 재검색을 지원합니다.

---

## 🛠️ 기술 스택
* **Backend:** Python, FastAPI, PyTorch (`torchvision` ResNet-18), Pillow, Requests
* **Frontend:** HTML5, CSS3, JavaScript, Naver Maps JavaScript API v3 (Maps & Geocoder)
* **External APIs:** Naver Search API (Local / Blog), OpenWeather API

---

## 📁 프로젝트 구조
```text
├── index.html          # 서비스 메인 랜딩 페이지
├── appENG.html         # 영문 음식 분석 및 네이버 지도 기반 식당 추천 페이지
├── main.py             # FastAPI 백엔드 서버 및 추천/날씨/수동 검색 API
└── image/              # 랜딩 페이지 등 정적 이미지 리소스

📦 학습 모델 가중치 (kfood_ai_model.pth) 다운로드
GitHub 파일 용량 제한으로 인해 학습된 ResNet-18 모델 가중치 파일은 외부 링크로 제공합니다.

다운로드 링크: [kfood_ai_model.pth (Google Drive)](https://drive.google.com/file/d/1zvM5k6HO5gk5x44w7ApUOM_l_vmWUY7V/view?usp=sharing)

다운로드 후 프로젝트 루트 폴더(main.py와 동일한 위치)에 kfood_ai_model.pth 파일을 배치해 주세요.

⚙️ 실행 전 설정 안내
API 키 입력

main.py: /predict 및 /search_manual의 네이버 API client_id, client_secret과 get_weather_info의 OpenWeather API_KEY 값을 입력하세요.

appENG.html: 네이버 지도 스크립트(maps.js, maps-geocoder.js)의 ncpKeyId= 뒤에 발급받은 키를 입력하세요.

모델 파일 배치

위 안내 링크에서 내려받은 kfood_ai_model.pth를 프로젝트 루트 경로에 위치시킵니다.

서버 실행

Bash: uvicorn main:app --reload

📚 데이터 출처 (Data Attribution)
본 프로젝트의 한식 이미지 분류 모델(kfood_ai_model.pth)은 AI허브(AI Hub)에서 제공하는 「[한국 이미지(음식)]」 데이터를 활용하여 학습한 2차 저작물입니다.

원본 데이터셋은 AI허브 이용정책에 따라 공개 저장소에 포함하지 않았으며, 데이터에 대한 권리는 원저작자 및 AI허브(https://aihub.or.kr)에 있습니다.
