# 高速公路車流辨識與比較 Dashboard

以 Flask 建立的雙來源車流辨識專案。畫面同時顯示 Stream A 的 `traffic_demo.mp4` 及 Stream B，並在下方比較 `car`、`truck`、`bus` 的即時數量與累積跨線量。

## 功能

- YOLOv8 偵測 COCO 的 `car`、`truck`、`bus`
- 輕量中心點追蹤器為物件維持追蹤 ID
- 虛擬計數線只計入每一 ID 第一次跨線，降低逐影格重複累加
- 兩個串流各自顯示目前車數、各車種累積通過量、上下行方向與推論 FPS
- Stream B 直接連接站點所使用的官方 MJPEG，失敗時改抓官方 JPEG 快照，最後才使用 MP4 備援
- `重設跨線計數` 按鈕會清除累積量，不會中斷影像

## 專案結構

```text
20261221/
├── app.py                 # Flask 路由與服務入口
├── traffic_engine.py      # YOLO 推論、追蹤、跨線計數、MJPEG
├── traffic_demo.mp4       # Stream A 與備援影片
├── yolov8n.pt             # YOLOv8n 預訓練模型
├── templates/index.html   # Dashboard 頁面
├── static/                # CSS 與前端即時統計
├── .env.example           # 直接 CCTV 串流端點設定範例
└── requirements.txt
```

## 安裝與執行（VS Code）

在 VS Code 開啟 `20261221` 資料夾後，使用 PowerShell：

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python app.py
```

開啟 <http://127.0.0.1:5000>。

建議使用 Python 3.13。此電腦雖也有 Python 3.14，但 YOLO 所需的 PyTorch 套件在 3.13 的相容性較穩定。

## 部署到 Render 免費空間

這個目錄已經包含 Render 所需設定：

| 檔案 | 用途 |
|---|---|
| `render.yaml` | Render Blueprint：免費 Python Web Service、建置與啟動指令 |
| `.python-version` | 固定使用 Python 3.13，避免平台預設 Python 版本變動 |
| `requirements.txt` | 包含雲端用的 `gunicorn` 與無 GUI 的 `opencv-python-headless` |

### 1. 上傳到 GitHub

在 VS Code 的終端機進入此資料夾後，建立 Git Repository 並推送到 GitHub。不要上傳 `.venv`。

```powershell
git init
git add .
git commit -m "Deploy traffic vision dashboard"
git branch -M main
git remote add origin https://github.com/<你的帳號>/highway-traffic-vision.git
git push -u origin main
```

也可以在 GitHub 網頁建立空白 Repository 後，以 VS Code 的「Source Control」介面發布。

### 2. 建立 Render Web Service

1. 登入 [Render](https://render.com/)，選擇 **New → Blueprint**。
2. 連接 GitHub，選擇此 Repository 與 `main` 分支。
3. Render 會讀取根目錄的 `render.yaml`。確認服務名稱；若名稱重複，改成自己的英數小寫與連字號名稱。
4. 按 **Apply**，等待 Build 與 Deploy 完成。
5. 部署完成後，Render 會提供 `https://...onrender.com` 網址。開啟網址即可展示 Dashboard。

### 3. 部署後檢查

在瀏覽器開啟下列網址，應回傳 JSON：

```text
https://<你的-render-網址>/health
```

正常時可看到 `"ok": true` 與 `"model_ready": true`。若第一次開啟等待較久，請查看 Render 的 Logs，等待 YOLO 權重載入完成。

### 免費方案限制

- Render 免費 Web Service 在約 15 分鐘無請求後會休眠；再次開啟需要等待喚醒。
- 這是 CPU 推論展示，速度通常低於本機電腦，且不適合長時間或多人同時使用。
- 已提供 `/health` 作為 Render Health Check。不要設定多個 Gunicorn workers，否則每個 worker 都會重複載入 YOLO 模型並重複抓取 CCTV。
- 若雲端無法讀取官方 CCTV，Dashboard 會自動改用專案內的 MP4 備援，且畫面會標示來源，不會宣稱為 LIVE。

## Stream B 與 CCTV 注意事項

Stream B 的站點頁面是 [國道一號南向 1K+000](https://www.1968services.tw/cam/n1-s-1k+000)。它是提供人員瀏覽的網頁，不保證是 OpenCV 可讀取的影像串流，也不應把該 HTML 網址直接當作 `cv2.VideoCapture()` 輸入。

程式預設使用站點頁面所引用的官方 MJPEG：

```text
https://cctvn.freeway.gov.tw/abs2mjpg/bmjpg?camera=10110
```

若已取得站方授權且要改用另一個可用的直接影像端點，可在 PowerShell 設定：

```text
CAMERA_STREAM_URL=<permitted-direct-stream-url>
```

```powershell
$env:CAMERA_STREAM_URL = "<permitted-direct-stream-url>"
python app.py
```

MJPEG 失敗時，B 會標示 `LIVE · official CCTV snapshot (1 s refresh)`；兩者都無法連線才標示 `MP4 · local fallback`，不會誤稱為 LIVE。

## 計數定義

| 欄位 | 意義 |
|---|---|
| 畫面中 | 此影格可追蹤到的車輛數，不是流量 |
| 累積通過 | 追蹤 ID 第一次跨過計數線的車輛數 |
| 下行／上行 | 依車輛中心點跨線方向的累積數 |

預設計數線位於畫面高度的 60%。可用 `COUNT_LINE_RATIO` 調整位置；實際正式量測前應針對攝影機角度與人工計數結果校正。

## 已知限制與建議

- 預訓練 COCO 模型用於課堂示範；若要提高高速公路場景中的 `car / truck / bus` 分類準確度，應依簡報流程以 Roboflow 標註資料並訓練 `best.pt`。
- 中心點追蹤器在遮擋、鏡頭晃動或車輛密集時可能發生 ID switch。正式專案建議改用 ByteTrack，並以人工跨線量 N 和模型估計 M 量測誤差。
- Stream A 和 B 共用同一支備援影片時，只適合確認系統功能，不代表兩個不同路段的真實比較結果。
