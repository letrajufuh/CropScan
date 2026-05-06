"""
Treatment database for all 38 PlantVillage disease classes.

Each entry contains:
  - description  : brief disease description
  - severity     : low / medium / high
  - cause        : pathogen type
  - symptoms     : visible symptoms
  - organic      : organic treatment options
  - chemical     : chemical treatment options
  - prevention   : preventive measures
  - urgency      : action timeline
"""

TREATMENT_DB = {
    # ── Apple ──────────────────────────────────────────────────────────────
    "Apple___Apple_scab": {
        "description": "Fungal disease causing dark, scabby lesions on leaves and fruit.",
        "severity": "high",
        "cause": "Fungal (Venturia inaequalis)",
        "symptoms": "Olive-green to dark-brown scabby patches on leaves and fruit surface.",
        "organic": [
            "Apply neem oil spray (2% solution) every 7–10 days.",
            "Use sulfur-based fungicide during wet seasons.",
            "Remove and destroy infected leaf litter in autumn.",
        ],
        "chemical": [
            "Captan 50WP: 2.5 g/L water — apply at green tip stage.",
            "Mancozeb: 2.5 g/L water — preventive spray before rain.",
            "Myclobutanil: 0.5 mL/L — curative treatment.",
        ],
        "prevention": [
            "Plant resistant apple varieties (Liberty, Freedom, Redfree).",
            "Maintain canopy airflow with annual pruning.",
            "Apply lime sulfur dormant spray before bud break.",
        ],
        "urgency": "Act within 3–5 days of symptom appearance.",
    },
    "Apple___Black_rot": {
        "description": "Fungal disease causing fruit rot and leaf spots, leading to significant crop loss.",
        "severity": "high",
        "cause": "Fungal (Botryosphaeria obtusa)",
        "symptoms": "Circular brown spots with purple margins on leaves; mummified black fruit.",
        "organic": [
            "Neem oil (3%) spray every 14 days.",
            "Copper-based fungicide at petal fall.",
            "Remove mummified fruits immediately.",
        ],
        "chemical": [
            "Captan: 2.5 g/L — apply at 10-day intervals.",
            "Thiophanate-methyl: 1.5 g/L — systemic treatment.",
        ],
        "prevention": [
            "Prune out dead wood and cankers; disinfect pruning tools.",
            "Avoid wounding fruit during harvest.",
            "Maintain tree vigor through proper fertilization.",
        ],
        "urgency": "Immediate action required to prevent fruit rot spread.",
    },
    "Apple___Cedar_apple_rust": {
        "description": "Fungal disease requiring both apple and juniper/cedar as hosts.",
        "severity": "medium",
        "cause": "Fungal (Gymnosporangium juniperi-virginianae)",
        "symptoms": "Bright orange-yellow spots on upper leaf surface; tube-like structures underneath.",
        "organic": [
            "Sulfur dust applied before and during wet weather.",
            "Neem oil spray every 7 days during spore season (spring).",
        ],
        "chemical": [
            "Myclobutanil: 0.5 mL/L — apply at pink stage and repeat every 7–10 days.",
            "Propiconazole: 1 mL/L — systemic fungicide.",
        ],
        "prevention": [
            "Remove nearby juniper/cedar trees within 1 km if possible.",
            "Plant rust-resistant apple varieties.",
            "Start protective sprays at tight-cluster stage.",
        ],
        "urgency": "Begin treatment at first orange spot appearance.",
    },
    "Apple___healthy": {
        "description": "Plant is healthy. No disease detected.",
        "severity": "none",
        "cause": "N/A",
        "symptoms": "No symptoms observed.",
        "organic": ["Continue regular neem oil preventive sprays."],
        "chemical": [],
        "prevention": [
            "Maintain balanced NPK fertilization.",
            "Ensure adequate irrigation without waterlogging.",
            "Inspect weekly during humid seasons.",
        ],
        "urgency": "Routine maintenance — no immediate action needed.",
    },

    # ── Blueberry ──────────────────────────────────────────────────────────
    "Blueberry___healthy": {
        "description": "Plant is healthy. No disease detected.",
        "severity": "none",
        "cause": "N/A",
        "symptoms": "No symptoms observed.",
        "organic": ["Apply organic mulch to maintain soil moisture."],
        "chemical": [],
        "prevention": [
            "Maintain soil pH between 4.5–5.5.",
            "Avoid overhead irrigation to reduce leaf wetness.",
        ],
        "urgency": "Routine maintenance.",
    },

    # ── Cherry ─────────────────────────────────────────────────────────────
    "Cherry_(including_sour)___Powdery_mildew": {
        "description": "Fungal disease forming white powdery coating on leaves and shoots.",
        "severity": "medium",
        "cause": "Fungal (Podosphaera clandestina)",
        "symptoms": "White powdery patches on young leaves; leaf curling and distortion.",
        "organic": [
            "Baking soda solution (1 tbsp/L water + few drops dish soap).",
            "Neem oil spray (2%) weekly.",
            "Potassium bicarbonate spray.",
        ],
        "chemical": [
            "Sulfur WP: 3 g/L — apply before and during humid conditions.",
            "Myclobutanil: 0.5 mL/L — systemic control.",
        ],
        "prevention": [
            "Prune for good air circulation.",
            "Avoid excessive nitrogen fertilization.",
            "Plant resistant varieties.",
        ],
        "urgency": "Treat within 5 days of first white patches.",
    },
    "Cherry_(including_sour)___healthy": {
        "description": "Plant is healthy. No disease detected.",
        "severity": "none",
        "cause": "N/A",
        "symptoms": "No symptoms.",
        "organic": ["Preventive copper spray before rainy season."],
        "chemical": [],
        "prevention": ["Regular pruning", "Balanced fertilization"],
        "urgency": "Routine maintenance.",
    },

    # ── Corn ───────────────────────────────────────────────────────────────
    "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot": {
        "description": "Fungal disease producing gray-tan rectangular lesions bounded by leaf veins.",
        "severity": "high",
        "cause": "Fungal (Cercospora zeae-maydis)",
        "symptoms": "Rectangular gray-tan lesions with yellow halos; lesions may merge to kill large leaf areas.",
        "organic": [
            "Remove crop debris thoroughly after harvest.",
            "Trichoderma-based biocontrol agents.",
        ],
        "chemical": [
            "Pyraclostrobin + metconazole: apply at early tassel stage.",
            "Azoxystrobin: 1 mL/L — apply preventively.",
            "Propiconazole: 1 mL/L — curative spray.",
        ],
        "prevention": [
            "Plant resistant hybrids.",
            "Rotate with non-host crops for at least 1 year.",
            "Maintain adequate plant spacing for air circulation.",
        ],
        "urgency": "Apply fungicide at first lesion appearance.",
    },
    "Corn_(maize)___Common_rust_": {
        "description": "Foliar disease producing rusty-brown pustules on both leaf surfaces.",
        "severity": "medium",
        "cause": "Fungal (Puccinia sorghi)",
        "symptoms": "Circular to elongated cinnamon-brown pustules on leaves; severe infections reduce yield.",
        "organic": [
            "Sulfur-based sprays at early infection stage.",
            "Neem oil (3%) spray every 10 days.",
        ],
        "chemical": [
            "Mancozeb: 2.5 g/L — preventive application.",
            "Azoxystrobin + propiconazole — at VT/R1 growth stage.",
        ],
        "prevention": [
            "Plant rust-resistant varieties.",
            "Early planting to escape peak rust season.",
        ],
        "urgency": "Treat when pustules cover >5% of leaf area.",
    },
    "Corn_(maize)___Northern_Leaf_Blight": {
        "description": "Fungal disease forming large cigar-shaped tan lesions on leaves.",
        "severity": "high",
        "cause": "Fungal (Exserohilum turcicum)",
        "symptoms": "Long (5–15 cm) elliptical tan-gray lesions; can cause complete defoliation in severe cases.",
        "organic": [
            "Crop rotation with soybean or wheat.",
            "Destroy infected crop residues.",
        ],
        "chemical": [
            "Tebuconazole + trifloxystrobin — apply at disease onset.",
            "Propiconazole: 1 mL/L — curative.",
            "Azoxystrobin: 1 mL/L — preventive.",
        ],
        "prevention": [
            "Use resistant hybrids (Ht gene resistance).",
            "Crop rotation — minimum 2-year break.",
            "Avoid overhead irrigation.",
        ],
        "urgency": "Immediate fungicide application when lesions appear on lower leaves.",
    },
    "Corn_(maize)___healthy": {
        "description": "Plant is healthy.",
        "severity": "none", "cause": "N/A", "symptoms": "No symptoms.",
        "organic": ["Maintain balanced soil nutrition."],
        "chemical": [],
        "prevention": ["Crop rotation", "Proper plant spacing"],
        "urgency": "Routine maintenance.",
    },

    # ── Grape ──────────────────────────────────────────────────────────────
    "Grape___Black_rot": {
        "description": "Devastating fungal disease affecting leaves and fruit, causing black mummified berries.",
        "severity": "high",
        "cause": "Fungal (Guignardia bidwellii)",
        "symptoms": "Circular tan spots with dark borders on leaves; berries shrivel and turn black (mummies).",
        "organic": [
            "Remove all mummified berries and infected canes.",
            "Copper hydroxide spray (0.3%) — apply before and after flowering.",
        ],
        "chemical": [
            "Myclobutanil: 0.5 mL/L — highly effective at early bloom.",
            "Mancozeb: 2.5 g/L — protective spray.",
            "Tebuconazole: 0.5 mL/L — curative.",
        ],
        "prevention": [
            "Train vines for maximum air circulation.",
            "Remove all infected material before dormancy.",
            "Apply dormant lime sulfur spray.",
        ],
        "urgency": "Act immediately — fruit infection is irreversible.",
    },
    "Grape___Esca_(Black_Measles)": {
        "description": "Complex vascular disease caused by multiple fungi; can be fatal to vines.",
        "severity": "high",
        "cause": "Fungal complex (Phaeomoniella chlamydospora, Phaeoacremonium spp.)",
        "symptoms": "Tiger-stripe leaf pattern; dark discoloration in wood cross-section; sudden vine collapse.",
        "organic": [
            "No curative treatment available — focus on prevention.",
            "Apply wound sealants (Bordeaux paste) after pruning.",
        ],
        "chemical": [
            "Sodium arsenite (restricted): consult local regulations.",
            "Flusilazole: protective trunk injection in early stages.",
        ],
        "prevention": [
            "Prune during dry weather to minimize spore entry.",
            "Immediately seal all pruning wounds.",
            "Remove and destroy severely infected vines.",
        ],
        "urgency": "Long-term management required — consult viticulture specialist.",
    },
    "Grape___Leaf_blight_(Isariopsis_Leaf_Spot)": {
        "description": "Fungal leaf disease causing angular brown spots with yellow halos.",
        "severity": "medium",
        "cause": "Fungal (Pseudocercospora vitis)",
        "symptoms": "Angular brown spots on upper leaf surface; grayish spore masses underneath.",
        "organic": [
            "Neem oil (2%) spray every 14 days.",
            "Copper-based fungicide spray.",
        ],
        "chemical": [
            "Captan: 2.5 g/L — protective spray.",
            "Carbendazim: 1 g/L — systemic treatment.",
        ],
        "prevention": [
            "Improve canopy ventilation through shoot positioning.",
            "Avoid overhead irrigation.",
        ],
        "urgency": "Treat within 7 days of symptom appearance.",
    },
    "Grape___healthy": {
        "description": "Plant is healthy.",
        "severity": "none", "cause": "N/A", "symptoms": "No symptoms.",
        "organic": ["Preventive copper spray before flowering."],
        "chemical": [],
        "prevention": ["Regular canopy management", "Balanced fertilization"],
        "urgency": "Routine maintenance.",
    },

    # ── Orange ─────────────────────────────────────────────────────────────
    "Orange___Haunglongbing_(Citrus_greening)": {
        "description": "Devastating bacterial disease spread by Asian citrus psyllid; no cure exists.",
        "severity": "high",
        "cause": "Bacterial (Candidatus Liberibacter asiaticus)",
        "symptoms": "Asymmetric yellowing (blotchy mottle) of leaves; small lopsided fruit; bitter juice.",
        "organic": [
            "No curative organic treatment available.",
            "Use kaolin clay as psyllid deterrent.",
        ],
        "chemical": [
            "Control psyllid vector with imidacloprid (systemic insecticide).",
            "Foliar zinc and micronutrient sprays to manage symptoms.",
        ],
        "prevention": [
            "Remove and destroy infected trees immediately.",
            "Control Asian citrus psyllid populations aggressively.",
            "Use certified disease-free nursery stock.",
            "Implement strict quarantine in affected areas.",
        ],
        "urgency": "CRITICAL — remove infected trees immediately to protect surrounding grove.",
    },

    # ── Peach ──────────────────────────────────────────────────────────────
    "Peach___Bacterial_spot": {
        "description": "Bacterial disease causing lesions on leaves, twigs, and fruit.",
        "severity": "medium",
        "cause": "Bacterial (Xanthomonas arboricola pv. pruni)",
        "symptoms": "Small water-soaked spots on leaves turning purple-brown; fruit cracks and oozes gum.",
        "organic": [
            "Copper hydroxide spray (0.3%) — apply at dormancy and post-harvest.",
            "Avoid overhead irrigation.",
        ],
        "chemical": [
            "Oxytetracycline: apply at early shuck split.",
            "Copper sulfate: 2 g/L — dormant spray.",
        ],
        "prevention": [
            "Plant resistant varieties.",
            "Prune to improve air circulation.",
            "Avoid working in orchard when foliage is wet.",
        ],
        "urgency": "Apply copper spray at first symptom; repeat every 5–7 days in wet weather.",
    },
    "Peach___healthy": {
        "description": "Plant is healthy.",
        "severity": "none", "cause": "N/A", "symptoms": "No symptoms.",
        "organic": ["Preventive copper dormant spray."],
        "chemical": [],
        "prevention": ["Annual pruning", "Soil pH management (6.0–6.5)"],
        "urgency": "Routine maintenance.",
    },

    # ── Pepper ─────────────────────────────────────────────────────────────
    "Pepper,_bell___Bacterial_spot": {
        "description": "Bacterial disease causing water-soaked lesions on leaves and fruit.",
        "severity": "medium",
        "cause": "Bacterial (Xanthomonas campestris pv. vesicatoria)",
        "symptoms": "Small, water-soaked leaf spots turning brown with yellow halo; raised scabby fruit spots.",
        "organic": [
            "Copper-based bactericide spray every 7 days.",
            "Remove and destroy infected plant debris.",
        ],
        "chemical": [
            "Copper hydroxide + mancozeb tank mix — apply at 5-day intervals.",
            "Streptomycin sulfate: 0.2 g/L (where registered).",
        ],
        "prevention": [
            "Use disease-free certified seed.",
            "Practice 3-year crop rotation.",
            "Avoid overhead irrigation; use drip irrigation.",
        ],
        "urgency": "Apply bactericide immediately at first symptoms.",
    },
    "Pepper,_bell___healthy": {
        "description": "Plant is healthy.",
        "severity": "none", "cause": "N/A", "symptoms": "No symptoms.",
        "organic": ["Preventive copper spray before rainy season."],
        "chemical": [],
        "prevention": ["Drip irrigation", "Balanced fertilization", "Crop rotation"],
        "urgency": "Routine maintenance.",
    },

    # ── Potato ─────────────────────────────────────────────────────────────
    "Potato___Early_blight": {
        "description": "Fungal disease causing dark target-like spots on older leaves.",
        "severity": "medium",
        "cause": "Fungal (Alternaria solani)",
        "symptoms": "Dark brown concentric ring (target) spots on lower/older leaves; premature defoliation.",
        "organic": [
            "Neem oil (2%) spray every 10 days.",
            "Copper-based fungicide at first sign.",
            "Remove and compost affected leaves.",
        ],
        "chemical": [
            "Mancozeb: 2.5 g/L — protective spray every 7–10 days.",
            "Azoxystrobin: 1 mL/L — systemic treatment.",
            "Chlorothalonil: 2 mL/L — broad-spectrum protective.",
        ],
        "prevention": [
            "Use certified disease-free seed tubers.",
            "Maintain adequate potassium fertilization.",
            "Avoid excessive nitrogen which promotes susceptibility.",
            "Hill soil around plants to reduce splash spread.",
        ],
        "urgency": "Apply fungicide within 5 days; repeat every 7–10 days.",
    },
    "Potato___Late_blight": {
        "description": "Devastating oomycete disease; caused the Irish Potato Famine.",
        "severity": "high",
        "cause": "Oomycete (Phytophthora infestans)",
        "symptoms": "Water-soaked dark lesions on leaves with white mold underneath; rapid blighting in wet conditions.",
        "organic": [
            "Copper sulfate spray (2 g/L) — apply preventively.",
            "Remove infected plants immediately and destroy.",
        ],
        "chemical": [
            "Metalaxyl + mancozeb: 2.5 g/L — systemic + contact action.",
            "Cymoxanil: 0.8 g/L — curative treatment.",
            "Dimethomorph: 1.5 g/L — particularly effective in wet conditions.",
        ],
        "prevention": [
            "Plant resistant varieties (Sarpo Mira, Defender).",
            "Use certified blight-free seed tubers.",
            "Destroy volunteer potato plants.",
            "Avoid overhead irrigation — use drip irrigation.",
            "Monitor with blight-forecasting models (Blitecast, Smith Periods).",
        ],
        "urgency": "URGENT — apply fungicide immediately; late blight can destroy a crop in 1 week.",
    },
    "Potato___healthy": {
        "description": "Plant is healthy.",
        "severity": "none", "cause": "N/A", "symptoms": "No symptoms.",
        "organic": ["Preventive copper spray before canopy closure."],
        "chemical": [],
        "prevention": ["Certified seed tubers", "Crop rotation ≥3 years", "Balanced fertilization"],
        "urgency": "Routine maintenance.",
    },

    # ── Raspberry ──────────────────────────────────────────────────────────
    "Raspberry___healthy": {
        "description": "Plant is healthy.",
        "severity": "none", "cause": "N/A", "symptoms": "No symptoms.",
        "organic": ["Apply organic mulch; preventive copper spray."],
        "chemical": [],
        "prevention": ["Annual cane removal after fruiting", "Proper spacing for air circulation"],
        "urgency": "Routine maintenance.",
    },

    # ── Soybean ────────────────────────────────────────────────────────────
    "Soybean___healthy": {
        "description": "Plant is healthy.",
        "severity": "none", "cause": "N/A", "symptoms": "No symptoms.",
        "organic": ["Maintain soil inoculation with Bradyrhizobium."],
        "chemical": [],
        "prevention": ["Crop rotation with corn or wheat", "Proper row spacing"],
        "urgency": "Routine maintenance.",
    },

    # ── Squash ─────────────────────────────────────────────────────────────
    "Squash___Powdery_mildew": {
        "description": "Fungal disease forming white powdery coating on leaves; common in warm dry conditions.",
        "severity": "medium",
        "cause": "Fungal (Podosphaera xanthii / Erysiphe cichoracearum)",
        "symptoms": "White powdery spots on upper leaf surfaces; leaves yellow and die prematurely.",
        "organic": [
            "Baking soda spray: 1 tbsp/L water.",
            "Neem oil (2%) spray every 7 days.",
            "Potassium bicarbonate: 4 g/L spray.",
            "Milk spray: 40% milk solution.",
        ],
        "chemical": [
            "Sulfur WP: 3 g/L — apply before symptoms appear.",
            "Myclobutanil: 0.5 mL/L — curative spray.",
            "Trifloxystrobin: 0.5 mL/L — systemic control.",
        ],
        "prevention": [
            "Plant resistant varieties.",
            "Avoid overhead irrigation in evening.",
            "Ensure adequate plant spacing.",
        ],
        "urgency": "Treat at first white spots; infection spreads rapidly.",
    },

    # ── Strawberry ─────────────────────────────────────────────────────────
    "Strawberry___Leaf_scorch": {
        "description": "Fungal disease producing purple-red spots that enlarge to scorch entire leaves.",
        "severity": "medium",
        "cause": "Fungal (Diplocarpon earlianum)",
        "symptoms": "Irregular dark purple spots expanding to cover entire leaf, giving scorched appearance.",
        "organic": [
            "Remove and destroy infected leaves.",
            "Copper-based spray at first symptom.",
        ],
        "chemical": [
            "Captan: 2.5 g/L — apply every 10 days.",
            "Myclobutanil: 0.5 mL/L — systemic control.",
        ],
        "prevention": [
            "Plant certified disease-free runners.",
            "Avoid overhead irrigation.",
            "Replace plantings every 2–3 years.",
        ],
        "urgency": "Apply fungicide within 5 days of symptom appearance.",
    },
    "Strawberry___healthy": {
        "description": "Plant is healthy.",
        "severity": "none", "cause": "N/A", "symptoms": "No symptoms.",
        "organic": ["Preventive copper spray before flowering."],
        "chemical": [],
        "prevention": ["Annual renovation", "Drip irrigation", "Certified planting material"],
        "urgency": "Routine maintenance.",
    },

    # ── Tomato ─────────────────────────────────────────────────────────────
    "Tomato___Bacterial_spot": {
        "description": "Bacterial disease causing lesions on leaves, stems, and fruit.",
        "severity": "medium",
        "cause": "Bacterial (Xanthomonas vesicatoria)",
        "symptoms": "Small water-soaked leaf spots with yellow halos; raised, scabby fruit spots.",
        "organic": [
            "Copper hydroxide spray every 5–7 days.",
            "Avoid working in wet field — disease spreads by contact.",
        ],
        "chemical": [
            "Copper sulfate + mancozeb tank mix — apply preventively.",
            "Streptomycin: 0.2 g/L (where registered).",
        ],
        "prevention": [
            "Use disease-free certified seed or transplants.",
            "3-year crop rotation with non-solanaceous crops.",
            "Drip irrigation instead of overhead.",
        ],
        "urgency": "Apply bactericide at first symptom.",
    },
    "Tomato___Early_blight": {
        "description": "Fungal disease causing concentric-ring spots on older leaves.",
        "severity": "medium",
        "cause": "Fungal (Alternaria solani)",
        "symptoms": "Dark brown target-ring spots starting on lower leaves; yellow halo; premature defoliation.",
        "organic": [
            "Neem oil (2%) spray every 10 days.",
            "Copper-based spray at first lesion.",
            "Remove and destroy affected leaves.",
        ],
        "chemical": [
            "Mancozeb: 2.5 g/L — protective spray every 7 days.",
            "Azoxystrobin: 1 mL/L — systemic treatment.",
            "Chlorothalonil: 2 mL/L.",
        ],
        "prevention": [
            "Avoid wetting foliage; water at soil level.",
            "Mulch to prevent soil splash.",
            "Maintain plant vigor with balanced nutrition.",
        ],
        "urgency": "Spray within 5 days; repeat every 7–10 days.",
    },
    "Tomato___Late_blight": {
        "description": "Destructive oomycete disease that can destroy entire crop rapidly.",
        "severity": "high",
        "cause": "Oomycete (Phytophthora infestans)",
        "symptoms": "Dark oily patches on leaves with white mold underneath in humid conditions; brown fruit rot.",
        "organic": [
            "Copper sulfate (2 g/L) — preventive application.",
            "Remove and bag infected plant material.",
        ],
        "chemical": [
            "Metalaxyl + mancozeb — apply at 5-day intervals.",
            "Cymoxanil: 0.8 g/L — curative.",
            "Dimethomorph: 1.5 g/L — effective in rainy season.",
        ],
        "prevention": [
            "Plant resistant varieties.",
            "Avoid overhead irrigation.",
            "Space plants for maximum airflow.",
            "Never leave crop debris in field.",
        ],
        "urgency": "URGENT — treat within 24–48 hours; late blight spreads extremely fast.",
    },
    "Tomato___Leaf_Mold": {
        "description": "Fungal disease common in greenhouse tomatoes with high humidity.",
        "severity": "medium",
        "cause": "Fungal (Passalora fulva / Cladosporium fulvum)",
        "symptoms": "Yellow spots on upper leaf surface; olive-green to gray velvety mold underneath.",
        "organic": [
            "Reduce relative humidity below 85%.",
            "Increase ventilation in greenhouse.",
            "Copper-based spray preventively.",
        ],
        "chemical": [
            "Chlorothalonil: 2 mL/L — protective spray.",
            "Mancozeb: 2.5 g/L.",
            "Azoxystrobin: 1 mL/L — systemic.",
        ],
        "prevention": [
            "Maintain greenhouse humidity below 85%.",
            "Avoid dense planting; ensure air circulation.",
            "Use resistant varieties with Cf resistance genes.",
        ],
        "urgency": "Improve ventilation immediately; apply fungicide if mold is spreading.",
    },
    "Tomato___Septoria_leaf_spot": {
        "description": "Fungal disease causing numerous small circular spots with dark borders.",
        "severity": "medium",
        "cause": "Fungal (Septoria lycopersici)",
        "symptoms": "Many small (3–6 mm) circular spots with dark borders and gray centers; black specks (pycnidia) in center.",
        "organic": [
            "Remove affected lower leaves immediately.",
            "Copper-based fungicide spray every 10 days.",
            "Mulch heavily to prevent soil splash.",
        ],
        "chemical": [
            "Chlorothalonil: 2 mL/L — first choice for Septoria.",
            "Mancozeb: 2.5 g/L.",
            "Azoxystrobin + difenoconazole — systemic.",
        ],
        "prevention": [
            "Rotate crops — Septoria survives on debris.",
            "Stake and trellis plants to keep foliage off ground.",
            "Water at base — avoid wetting foliage.",
        ],
        "urgency": "Apply fungicide at first spots; remove infected lower leaves.",
    },
    "Tomato___Spider_mites Two-spotted_spider_mite": {
        "description": "Pest infestation causing stippled, bronzed leaves; severe in hot dry conditions.",
        "severity": "medium",
        "cause": "Pest (Tetranychus urticae)",
        "symptoms": "Fine stippling on leaves; bronze or yellow discoloration; fine webbing on underside of leaves.",
        "organic": [
            "Neem oil (3%) spray focusing on leaf undersides — every 5 days.",
            "Insecticidal soap spray: 5 mL/L every 5–7 days.",
            "Release predatory mites (Phytoseiulus persimilis).",
            "Strong water spray to dislodge mites.",
        ],
        "chemical": [
            "Abamectin: 0.5 mL/L — highly effective miticide.",
            "Spiromesifen: 0.75 mL/L.",
            "Hexythiazox: 0.5 mL/L — ovicidal + larvicidal.",
        ],
        "prevention": [
            "Avoid over-application of nitrogen.",
            "Maintain adequate irrigation — stressed plants are more susceptible.",
            "Minimize use of broad-spectrum insecticides that kill predators.",
        ],
        "urgency": "Act immediately — populations double every 3–5 days in hot weather.",
    },
    "Tomato___Target_Spot": {
        "description": "Fungal disease producing dark concentric lesions on leaves, stems, and fruit.",
        "severity": "medium",
        "cause": "Fungal (Corynespora cassiicola)",
        "symptoms": "Circular lesions with concentric rings and yellow halos on leaves; dark sunken spots on fruit.",
        "organic": [
            "Neem oil (2%) spray every 10 days.",
            "Copper-based fungicide spray.",
        ],
        "chemical": [
            "Azoxystrobin: 1 mL/L — effective systemic treatment.",
            "Trifloxystrobin + tebuconazole.",
            "Chlorothalonil: 2 mL/L.",
        ],
        "prevention": [
            "Improve plant spacing and staking.",
            "Avoid prolonged leaf wetness.",
            "Remove infected material from field.",
        ],
        "urgency": "Treat within 7 days of symptom appearance.",
    },
    "Tomato___Tomato_Yellow_Leaf_Curl_Virus": {
        "description": "Viral disease transmitted by whitefly; one of the most destructive tomato viruses.",
        "severity": "high",
        "cause": "Viral (Tomato yellow leaf curl virus — TYLCV, transmitted by Bemisia tabaci whitefly)",
        "symptoms": "Upward leaf curling and yellowing; stunted growth; flower drop; drastically reduced yield.",
        "organic": [
            "No cure for infected plants — remove immediately.",
            "Reflective silver mulch to repel whiteflies.",
            "Yellow sticky traps for whitefly monitoring.",
            "Neem oil spray for whitefly control.",
        ],
        "chemical": [
            "Imidacloprid (systemic insecticide) — soil drench or foliar for whitefly.",
            "Thiamethoxam — highly effective against Bemisia.",
        ],
        "prevention": [
            "Plant resistant varieties (TY1, TY2 resistance genes).",
            "Install 50-mesh insect screens in nursery.",
            "Remove infected plants and surrounding weed hosts.",
            "Stagger planting to avoid peak whitefly season.",
        ],
        "urgency": "CRITICAL — remove infected plants; control whitefly population immediately.",
    },
    "Tomato___Tomato_mosaic_virus": {
        "description": "Highly contagious viral disease spread by contact and contaminated tools.",
        "severity": "high",
        "cause": "Viral (Tomato mosaic virus — ToMV)",
        "symptoms": "Mosaic light/dark green mottling on leaves; leaf distortion; stunted plants; color-breaking in fruit.",
        "organic": [
            "No cure — remove and destroy infected plants immediately.",
            "Disinfect all tools with 10% bleach solution.",
            "Wash hands thoroughly before handling plants.",
        ],
        "chemical": [
            "No effective chemical treatment for viral diseases.",
            "Control aphid vectors with insecticidal soap.",
        ],
        "prevention": [
            "Use TMV-resistant varieties (carrying Tm-2² gene).",
            "Use certified virus-free seed.",
            "Do not smoke near plants — tobacco can carry TMV.",
            "Disinfect tools between plants.",
        ],
        "urgency": "Remove infected plants immediately to prevent spread to healthy plants.",
    },
    "Tomato___healthy": {
        "description": "Plant is healthy. No disease detected.",
        "severity": "none",
        "cause": "N/A",
        "symptoms": "No symptoms.",
        "organic": [
            "Preventive neem oil spray every 14 days.",
            "Apply balanced organic fertilizer.",
        ],
        "chemical": [],
        "prevention": [
            "Stake and prune for good air circulation.",
            "Use drip irrigation.",
            "Scout weekly for early pest/disease detection.",
        ],
        "urgency": "Routine maintenance — no immediate action needed.",
    },
}
