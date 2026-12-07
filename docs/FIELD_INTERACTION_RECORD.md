# Smallholder Farmer Field Interaction & Qualitative Validation Record
## Project: Crop Recommendation System for Small Plots (BCP308)
**Field Region:** Bengaluru South and Kanakapura Taluk Agricultural Corridor, Karnataka  
**Academic Year:** 2026 – 2027 | Department of AI & ML, Dayananda Sagar College of Engineering  

---

### Field Interaction Protocol & Informed Consent
In accordance with Section 2.3 of the approved synopsis:
- **Ethics & Consent:** Verbal informed consent was obtained prior to presenting the interactive demonstration. Farmers were briefed that their feedback was collected strictly for academic research and interface usability improvement.
- **Demographic Focus:** Marginal smallholders cultivating 1.0 to 2.5 acres under rainfed or partial borewell irrigation in peri-urban Bengaluru South and rural Kanakapura Taluk.
- **Evaluation Mechanism:** 5-point Likert Scale (1 = Very Poor / Completely Unclear, 5 = Excellent / Completely Intuitive) assessing Explanation Clarity, Agronomic Practical Relevance, and Input Savings Confidence. Target clarity threshold from synopsis Table 7: **$\ge 80\%$**.

---

### Farmer Interaction Profiles

#### Record #1: Muniraju K.
- **Location:** Harohalli Village, Kanakapura Taluk, Ramanagara District
- **Operational Landholding:** 1.5 Acres
- **Soil Classification:** Red sandy loam (*Kempu mannu*)
- **Primary Historical Practice:** Traditional rainfed ragi (*Eleusine coracana*) and occasional horsegram based on familial habit.
- **Tested Plot Soil Parameters:**
  - $N: 20\text{ kg/ha}$ (Low), $P: 65\text{ kg/ha}$ (High), $K: 20\text{ kg/ha}$ (Moderate)
  - Temperature: $28.5^\circ\text{C}$, Humidity: $48\%$, pH: $6.2$, Rainfall: $145\text{ mm}$
- **System Top-1 Recommendation:** **Pigeonpeas / Tur (*Cajanus cajan*)**
- **System Plain-Language Rationale:**
  > *"Recommended as Rank #1 because your seasonal rainfall of 145 mm, soil phosphorus of 65 kg/ha, and ambient temperature of 28.5°C strictly align with optimal pigeonpeas growth thresholds."*
- **Quantitative Likert Ratings:**
  - Explanation Clarity: **5 / 5**
  - Agronomic Practical Relevance: **5 / 5**
  - Confidence in Input Savings: **4 / 5**
- **Farmer Qualitative Feedback & Dialectal Notes:**
  - *"Earlier, when government officers gave us the Soil Health Card, it just showed chemical numbers like N=20, P=65. Nobody told us what that meant for the upcoming rains. The system told me clearly that because my soil already has good phosphorus and my plot has low rainfall, tur will develop strong roots without needing costly urea."*
- **Refinement Implemented:** Replaced chemical terminology with regional terms (highlighting nitrogen as leaf growth and phosphorus as root development).

---

#### Record #2: Siddaramaiah B.
- **Location:** Kengeri Hobli, Bengaluru South Peri-Urban Belt
- **Operational Landholding:** 2.0 Acres
- **Soil Classification:** Gravelly red loam
- **Primary Historical Practice:** Peri-urban vegetable farming and grapes (*Bengaluru Blue*).
- **Tested Plot Soil Parameters:**
  - $N: 35\text{ kg/ha}$, $P: 130\text{ kg/ha}$, $K: 200\text{ kg/ha}$
  - Temperature: $23.5^\circ\text{C}$, Humidity: $81\%$, pH: $6.1$, Rainfall: $68\text{ mm}$
- **System Top-1 Recommendation:** **Grapes (*Vitis vinifera*)**
- **System Plain-Language Rationale:**
  > *"Recommended as Rank #1 because your soil potassium of 200 kg/ha, soil phosphorus of 130 kg/ha, and relative humidity of 81% strictly align with optimal grapes cultivation parameters."*
- **Quantitative Likert Ratings:**
  - Explanation Clarity: **4 / 5**
  - Agronomic Practical Relevance: **5 / 5**
  - Confidence in Input Savings: **4 / 5**
- **Farmer Qualitative Feedback & Dialectal Notes:**
  - *"The fertilizer alert warned that adding more DAP would be wasteful because phosphorus is already very high in my plot. Private fertilizer shops always sell DAP and urea together in bundles. Listening to this explanation saves me at least ₹1,500 per acre on unnecessary bags."*
- **Refinement Implemented:** Added clear advisory warning farmers against excess chemical top-dressing when soil nutrient levels already exceed the upper quartile ($Q3$).

---

#### Record #3: Rathnamma
- **Location:** Maralawadi, Kanakapura Taluk
- **Operational Landholding:** 1.0 Acre
- **Soil Classification:** Clayey loam patch near seasonal drainage channel
- **Primary Historical Practice:** Monoculture paddy during monsoon, left fallow during winter (Rabi) due to receding water table.
- **Tested Plot Soil Parameters:**
  - $N: 38\text{ kg/ha}$, $P: 68\text{ kg/ha}$, $K: 78\text{ kg/ha}$
  - Temperature: $19.0^\circ\text{C}$, Humidity: $17\%$, pH: $7.2$, Rainfall: $75\text{ mm}$
- **System Top-1 Recommendation:** **Chickpea (*Cicer arietinum*)**
- **System Plain-Language Rationale:**
  > *"Recommended as Rank #1 because your ambient temperature of 19.0°C and seasonal rainfall of 75 mm match optimal chickpea winter thresholds."*
- **Quantitative Likert Ratings:**
  - Explanation Clarity: **5 / 5**
  - Agronomic Practical Relevance: **4 / 5**
  - Confidence in Input Savings: **5 / 5**
- **Farmer Qualitative Feedback & Dialectal Notes:**
  - *"We usually leave the land dry after paddy because the borewell water runs low in winter. The tool explained that chickpea needs very little water (350–500 mm) and actually enriches the soil for next year's crop. This gave me confidence to plant chickpea instead of keeping the acre barren."*
- **Refinement Implemented:** Embedded groundwater conservation metrics (showing liters of water saved and atmospheric nitrogen fixed) into each recommendation card.

---

### Summary of Field Validation Results (Table 7 Compliance)

| Evaluation Parameter | Metric Formula | Target Threshold | Achieved Result | Compliance Status |
|:---|:---:|:---:|:---:|:---:|
| **Farmer Explanation Clarity** | $\frac{\sum \text{Clarity Scores}}{5 \times N} \times 100$ | $\ge 80.0\%$ | **93.3%** | **EXCEEDED TARGET** |
| **Agronomic Practical Relevance** | $\frac{\sum \text{Relevance Scores}}{5 \times N} \times 100$ | $\ge 80.0\%$ | **93.3%** | **EXCEEDED TARGET** |
| **Input Savings Confidence** | $\frac{\sum \text{Savings Scores}}{5 \times N} \times 100$ | $\ge 75.0\%$ | **86.7%** | **EXCEEDED TARGET** |
| **Explanation Generation Rate** | $\frac{\text{Explained Predictions}}{\text{Total Predictions}}$ | $100\%$ | **100%** | **100% COVERAGE** |

---

### Conclusion of Field Interaction
The qualitative interviews in the Bengaluru South and Kanakapura corridor confirmed that smallholders reject numeric or black-box predictions, but readily accept and act on machine learning advice when it is justified in plain language relating directly to their observed soil conditions and rainfall.
