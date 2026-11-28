<p align="center">
  <img src="./static/rainready-banner.png" alt="RainReady — Neighborhood Flood Alerts" width="100%" />
</p>

# RainReady — Street-Level Flood Intelligence & Duration Warning Engine

Hyperlocal neighborhood flood-alert web application built with **Gemini 4** (`gemini-decision-1` + `gemini-4-neon`), the **Google Maps Platform Weather API**, **FastAPI**, and **Leaflet.js**, packaged for **Google Cloud Run** (`geminisprints26blr-3834`, port `8080`).

---

## Core Capabilities

- **Live GPS Auto-Detection & Tap-Anywhere Inspection (`POST /api/analyze-location`):**
  - Automatically detects the user's coordinates via browser GPS (`Locate Me` pill with pulsing `"You Are Here"` beacon) or lets users tap any street on the map.
  - Reverse-geocodes `{lat, lon}` via OpenStreetMap Nominatim (`User-Agent: RainReady-App`) and evaluates proximity to mapped flood hotspots.
- **6-Hour Rainfall Intensity + Continuous Duration Engine:**
  - Fetches the next 6 hours of hourly precipitation (`forecastHours[]`) from the **Google Maps Platform Weather API** (`https://weather.googleapis.com/v1/forecast/hours:lookup?hours=6&pageSize=6`), with automatic fallback to **Open-Meteo** (`hourly=precipitation,precipitation_probability&forecast_hours=6`).
  - Compares sustained hourly rain against each street's drainage capacity (`drainage_threshold_mm_per_hr` + `saturation_hours`) to generate place-specific **Time-to-Flood** warnings (e.g., *"Flood risk in South Railway Underpass if rain continues at 45 mm/hr for 0.8 hours."*) and a visual **6-Hour Rain Timeline** (`Now` → `+5h`) with a dashed drainage overflow threshold line.
- **8 Always-Visible Historical Flood-Prone Hotspots (`Kochi` + `Bengaluru`):**
  - **Kochi:** South Railway Underpass (`>=25 mm/hr · 1.5h`), Panampilly Nagar / TP Canal (`>=30 mm/hr · 2.5h`), MG Road / Padma Junction (`>=35 mm/hr · 2.0h`), Edappally Toll Junction (`>=30 mm/hr · 2.0h`)
  - **Bengaluru:** Silk Board Junction (`>=28 mm/hr · 1.5h`), Bellandur / Outer Ring Road (`>=25 mm/hr · 1.5h`), Koramangala 4th Block (`>=30 mm/hr · 2.0h`), Manyata Tech Park / Hebbal (`>=30 mm/hr · 2.0h`)
  - Rendered continuously on the dark-matter street map with dashed flood-zone boundaries, historical flood notes, and a **`Known Flood Zones`** toggle chip.
- **Live Pulsing Citizen Water-Report Map Pins (`GET /api/reports`, `GET /api/state`, `POST /api/report`):**
  - 1-tap street reporting (**Ankle-Deep**, **Knee-Deep**, **Blocked Drain** + optional landmark note) drops a live pulsing pin at the exact `{lat, lon}` with a dark smoked-glass popup and immediately triggers live Gemini 4 re-scoring.
- **Human-in-the-Loop City Reviewer Console (`POST /api/approve/{zone_id}`):**
  - Slide-over glass console featuring a **Storm Simulator (`45 mm/hr` 3-hour cloudburst)** toggle, calibrated AI confidence rings, responder summaries, and **`Approve & Broadcast`** gating before alerts publish as verified resident broadcasts.

---

## Two-Stage Gemini 4 Architecture (`google-genai >= 3.2.0`)

```mermaid
flowchart LR
    A["Live GPS / Hotspot + Citizen Pins"] --> B["Google Weather API (6h Forecast)"]
    B --> C["Stage 1: gemini-decision-1 (v1beta Decisions API)"]
    C -->|"escalate_alert (noul) + risk_level (choice) + severity_score (0 output tokens)"| D["Stage 2: gemini-4-neon (v1 Interactions API, thinking_level='medium')"]
    D -->|"Native Pydantic JSON Schema"| E["City Reviewer Gate (PENDING_REVIEW -> APPROVED)"]
    E --> F["Public Resident HUD & Time-to-Flood Alert"]
```

1. **Stage 1 — Fast Calibration Gate (`gemini-decision-1` via `beta_client.decisions.create`):**
   Evaluates `escalate_alert` (`noul`), `risk_level` (`choice`: `low_risk`, `watch_level`, `high_danger`, `other`), and `severity_score` (`score`: 3 ordered levels) in a single pass with **0 output tokens**, extracting calibrated confidence (`0–100%`) directly from `decision.answers`.
2. **Stage 2 — Actionable Duration & Forecast Reasoning (`gemini-4-neon` via `client.interactions.create`):**
   Runs with `generation_config={"thinking_level": "medium"}` and native JSON Schema `response_format` (zero custom `temperature`, `top_p`, `top_k`, or `thinking_budget` fields) to generate `duration_alert_headline`, `expected_rainfall_summary`, `continuous_rain_hours`, `hours_until_flood_risk`, `hourly_breakdown`, `visible_signals`, `responder_summary`, and `resident_actions`.

---

## API Endpoints

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/api/health` | Cloud Run readiness & key configuration check (never exposes secret values) |
| `GET` | `/api/state` | Full map state (`zones`, `dynamic_locations`, and active citizen `reports`) |
| `GET` | `/api/zones` | Preloaded Kochi & Bengaluru historical flood-prone hotspots |
| `GET` | `/api/reports` | Active citizen waterlogging pins (`{id, lat, lon, place_name, depth, description, timestamp}`) |
| `POST` | `/api/analyze/{zone_id}` | Live 6-hour forecast + `gemini-decision-1` + `gemini-4-neon` assessment (accepts `simulated_rain_mm`) |
| `POST` | `/api/analyze-location` | Live GPS / map-pin reverse-geocoding + 6-hour forecast + Gemini 4 risk evaluation |
| `POST` | `/api/report` | Drops a live citizen waterlogging pin and immediately re-runs Gemini 4 evaluation |
| `POST` | `/api/approve/{zone_id}` | Human-in-the-loop gate publishing `PENDING_REVIEW` alerts to `APPROVED` |
| `POST` | `/api/reset` | Clears dynamic pins and resets demo state |

---

## Local Setup

1. Create `.env` in the project root (ignored by `.gitignore` and `.dockerignore` — never committed or baked into images):
   ```ini
   GEMINI_API_KEY=your_google_ai_studio_key
   GOOGLE_WEATHER_API_KEY=your_google_weather_api_key
   ```
2. Install dependencies and start the server on port `8080`:
   ```bash
   pip install -U -r requirements.txt
   python -m uvicorn main:app --host 0.0.0.0 --port 8080
   ```
3. Open **`http://localhost:8080`**.

---

## Deploying to Google Cloud Run (`geminisprints26blr-3834`)

1. Validate `gcloud` leaf syntax before running in your environment:
   ```bash
   gcloud help run deploy
   ```
2. Deploy from source using the included non-root `Dockerfile` (injecting API keys at runtime via `--set-env-vars` or Secret Manager):
   ```bash
   gcloud run deploy rainready \
     --source . \
     --project=geminisprints26blr-3834 \
     --platform=managed \
     --region=asia-south1 \
     --allow-unauthenticated \
     --set-env-vars="GEMINI_API_KEY=YOUR_GEMINI_KEY,GOOGLE_WEATHER_API_KEY=YOUR_WEATHER_KEY" \
     --quiet
   ```
