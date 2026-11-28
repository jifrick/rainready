# RainReady — 2:30 Hackathon Demo Video Script

**Target Runtime:** `2:30` (150 seconds — comfortably inside the 3:00 limit)  
**Companion Recording:** `demo_walkthrough.webm` (recorded live against `http://localhost:8080` with real Google Weather API + Gemini Decision 1 + Gemini 4 Neon calls)  
**Speaking Pace:** ~145 words per minute — conversational, urgent, and clear.

---

## `[0:00 – 0:35]` 1. The Problem — Why Weather Apps Fail Commuters

> **On Screen:** RainReady opens on the full-bleed dark street map of Kochi. Live GPS locks onto Ernakulam South near the South Railway Underpass, while dashed amber boundaries highlight historically flood-prone streets across Kochi and Bengaluru.

**Voiceover:**  
"Every monsoon in Kochi and Bengaluru, a ten-minute wrong turn into a flooded underpass can stall your engine, strand commuters, or put lives at risk.  

Yet standard weather apps only tell you *'80% chance of rain in your city.'* A commuter at Kochi's **South Railway Underpass** or Bengaluru's **Silk Board Junction** doesn't need citywide rain probability—they need to know **whether the rain falling over the next few hours will overwhelm their specific street's storm drains, and how much time they have left to act.**"

---

## `[0:35 – 1:15]` 2. The Solution & Live Street-Level Telemetry

> **On Screen:** Cursor highlights the **Locate Me (`My GPS`)** beacon, hovers over the dashed **Known Flood Zones** polygons in Kochi and switches across to **Bengaluru** (`Silk Board Junction`, `Bellandur / ORR`), then flies back to **South Railway Underpass** showing the **6-Hour Rain Timeline** (`Now` through `+5h`) and the dashed `Overflow 25 mm/hr` threshold line.

**Voiceover:**  
"Meet **RainReady**—street-level flood intelligence that tells you what to do next.  

The moment you open RainReady, **Locate Me** locks onto your live GPS coordinates, reverse-geocodes your exact neighborhood, and overlays **historically flood-prone hotspots** across both Kochi and Bengaluru—so you can see which low-lying culverts and canal corridors flood before a single drop falls.  

Under the hood, RainReady pulls the next **6 hours of hyperlocal hourly precipitation** from the **Google Maps Platform Weather API** and compares sustained rainfall duration against each street's physical drainage capacity—like `25 millimeters per hour` over `90 minutes` for the 1.8-meter sub-grade South Railway Underpass."

---

## `[1:15 – 2:05]` 3. Live Gemini 4 + Decisions API Multi-Model Loop

> **On Screen:** Cursor opens the **City Reviewer** slide-over console and toggles **Storm Simulator (`45 mm/hr`)** ON. Live `Now`, `+1h`, and `+2h` bars turn glowing crimson above the `25 mm/hr` overflow line as the Time-to-Flood banner updates. Next, cursor clicks **Report Water Here**, selects **Knee-Deep (`~45 cm`)**, types a quick landmark note, and clicks **Drop Pin & Submit Report**—dropping a pulsing crimson pin on the map and opening **"How AI calculated this"**.

**Voiceover:**  
"Let's watch our two-stage **Gemini 4** pipeline run live. When we trigger a sustained 3-hour **45 millimeter-per-hour** monsoon cloudburst—and a commuter submits a one-tap **Knee-Deep** report—a pulsing warning pin drops onto the exact street coordinate in real time.  

Every update runs a live two-model loop:  
First, **Gemini Decision 1** on the **Decisions API** acts as our zero-output-token calibration gate—scoring alert escalation, risk tier, and waterlogging severity in milliseconds with a calibrated **98% confidence score**.  
Second, **Gemini 4 Neon** at medium thinking synthesizes the 6-hour forecast, terrain elevation, and citizen pins through native Structured Outputs—generating a precise countdown warning: *'Flood risk in South Railway Underpass if rain continues at 45 mm/hr for 0.8 hours'*—plus concrete actions like relocating parked vehicles and avoiding the sub-grade approach."

---

## `[2:05 – 2:30]` 4. Human-in-the-Loop Civic Safety & Impact

> **On Screen:** Cursor moves to the **Alert Approval Console** on the right and clicks the emerald **Approve & Broadcast** button. The status flips to **Broadcast Live**, illuminating the **Verified Broadcast** badge and checklist cards on the Resident Map.

**Voiceover:**  
"Because public flood warnings affect traffic and emergency response, AI never broadcasts unchecked. Every evaluation enters the **City Reviewer Console** as `PENDING_REVIEW` first.  

With one click on **Approve & Broadcast**, municipal reviewers verify the calibrated confidence and publish plain-language safety steps to every resident on the map.  

Packaged on **Google Cloud Run** and powered live by **Google Weather**, **Gemini Decision 1**, and **Gemini 4 Neon**—**RainReady** turns raw rainfall forecasts into neighborhood-level time to act."
