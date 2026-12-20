"""Reference disease descriptions, symptoms, prevention, and management guidance
for all 38 PlantVillage classes supported by ml/models/disease_resnet50.onnx.

Notes:
- Keys match `raw_label` values in `ml/models/class_names.json` verbatim.
- Content reflects general integrated pest management (IPM) guidance from public
  university agricultural extension resources (University of Minnesota Extension,
  Penn State Extension, Cornell CALS / Vegetable MD Online, Purdue Extension,
  UF/IFAS Extension, UC IPM, and NDSU Extension).
- No specific chemical pesticide/fungicide dosage prescriptions are included;
  farmers should verify product approvals and rates locally.
"""

from __future__ import annotations

SOURCES = {
    "UMN": {
        "name": "University of Minnesota Extension",
        "url": "https://extension.umn.edu/plant-diseases",
    },
    "PSU": {
        "name": "Penn State Extension",
        "url": "https://extension.psu.edu/plants",
    },
    "CORNELL": {
        "name": "Cornell CALS — Vegetable MD / Plant Disease",
        "url": "https://www.vegetables.cornell.edu/pest-management/disease-factsheets/",
    },
    "UF_IFAS": {
        "name": "UF/IFAS Extension (University of Florida)",
        "url": "https://edis.ifas.ufl.edu/",
    },
    "UC_IPM": {
        "name": "UC Statewide Integrated Pest Management (UC IPM)",
        "url": "https://ipm.ucanr.edu/",
    },
    "PURDUE": {
        "name": "Purdue University Extension",
        "url": "https://extension.purdue.edu/",
    },
    "NDSU": {
        "name": "North Dakota State University Extension",
        "url": "https://www.ndsu.edu/agriculture/extension",
    },
    "TAMU": {
        "name": "Texas A&M AgriLife Extension",
        "url": "https://agrilifeextension.tamu.edu/",
    },
    "NC_STATE": {
        "name": "NC State Extension",
        "url": "https://content.ces.ncsu.edu/",
    },
}


def _healthy_entry(crop: str, note: str, source_key: str) -> dict:
    return {
        "description": (
            f"No visible disease symptoms were detected on this {crop.lower()} leaf based on "
            "the PlantVillage model classes."
        ),
        "symptoms": "Uniform green foliage without obvious lesions, spots, mold, curl, or bronzing.",
        "causes": "Healthy plant growth under adequate nutrition, water balance, and low disease pressure.",
        "prevention": [
            f"Continue regular field scouting—inspect undersides of {crop.lower()} leaves weekly.",
            "Maintain proper plant spacing and airflow to keep foliage dry.",
            "Water at the base rather than overhead whenever practical.",
            "Practice crop rotation and keep fields clear of diseased crop debris.",
        ],
        "management": note,
        "source": SOURCES[source_key],
    }


DISEASE_INFO: dict[str, dict] = {
    # --- Apple (4) ---
    "Apple___Apple_scab": {
        "description": "A common fungal disease of apple caused by Venturia inaequalis that affects leaves and fruit, especially during cool, wet springs.",
        "symptoms": "Olive-green to velvety dark brown or black spots on leaves; severe infection can cause yellowing, leaf curling, and premature leaf drop.",
        "causes": "Fungus Venturia inaequalis overwintering in fallen infected apple leaves and releasing spores during spring rains.",
        "prevention": [
            "Select scab-resistant apple cultivars when establishing new plantings.",
            "Rake and remove or destroy fallen leaves after autumn leaf drop.",
            "Prune canopies annually to improve air circulation and faster drying.",
            "Avoid overhead irrigation that keeps leaves wet for long periods.",
        ],
        "management": "Prioritize sanitation and canopy airflow. If scab recurs annually, consult a local horticultural extension service for timely, locally approved protectant options.",
        "source": SOURCES["UMN"],
    },
    "Apple___Black_rot": {
        "description": "A fungal disease of apple caused by Botryosphaeria obtusa producing leaf spots ('frogeye leaf spot'), fruit rot, and woody cankers.",
        "symptoms": "Small purple specks on leaves that enlarge into brown circular lesions with purple borders ('frogeye' appearance); fruit may develop firm brown rot with concentric rings.",
        "causes": "Fungus Botryosphaeria obtusa surviving in dead wood, branch cankers, and mummified fruit remaining on trees or the ground.",
        "prevention": [
            "Prune out dead branches, fire-blight-damaged twigs, and cankers during dormancy.",
            "Remove mummified fruit from trees and clear fallen debris.",
            "Maintain balanced tree nutrition and avoid mechanical bark injuries.",
        ],
        "management": "Sanitation is the primary control measure. Dispose of pruned infected wood away from the orchard and consult local extension specialists if disease pressure stays high.",
        "source": SOURCES["UMN"],
    },
    "Apple___Cedar_apple_rust": {
        "description": "A fungal disease caused by Gymnosporangium juniperi-virginianae that alternates between apple/crabapple trees and eastern red cedar (juniper).",
        "symptoms": "Bright yellow-orange spots on upper leaf surfaces that may turn orange-red with small black dots; tube-like spore structures can appear on leaf undersides.",
        "causes": "Fungus requiring both apple and juniper/eastern red cedar hosts to complete its life cycle, spread by windborne spores in spring.",
        "prevention": [
            "Plant rust-resistant apple varieties.",
            "Where practical, remove nearby eastern red cedar or ornamental juniper hosts (or prune galls from them in winter).",
            "Maintain open canopy structure to promote drying.",
        ],
        "management": "Because the fungus does not spread from apple to apple, breaking the host cycle and choosing resistant cultivars provide the strongest long-term control.",
        "source": SOURCES["PSU"],
    },
    "Apple___healthy": _healthy_entry(
        "Apple",
        "No disease treatment needed. Keep pruning annually for airflow, monitor for pests or early leaf spots, and verify soil nutrition periodically.",
        "UMN",
    ),

    # --- Blueberry (1) ---
    "Blueberry___healthy": _healthy_entry(
        "Blueberry",
        "No disease treatment needed. Maintain acidic soil conditions suitable for blueberries, mulch gently around roots, and scout for leaf or berry issues during humid weather.",
        "PSU",
    ),

    # --- Cherry (2) ---
    "Cherry_(including_sour)___Powdery_mildew": {
        "description": "A fungal disease caused by Podosphaera clandestina affecting cherry foliage and developing shoots, favored by warm, humid weather with moderate moisture.",
        "symptoms": "White to grayish powdery fungal growth on young leaves, curling or distortion of leaf margins, and stunted shoot tips.",
        "causes": "Fungus Podosphaera clandestina overwintering in buds and fallen leaves; spores spread easily by wind without requiring free water on leaves.",
        "prevention": [
            "Prune trees to open the canopy for sunlight penetration and airflow.",
            "Avoid excessive nitrogen fertilization that triggers overly lush, susceptible shoot growth.",
            "Remove infected shoot tips and manage fallen leaves in autumn.",
        ],
        "management": "Combine canopy management with balanced fertilization. If severe infection persists in commercial orchards, check with local extension experts for approved management schedules.",
        "source": SOURCES["UC_IPM"],
    },
    "Cherry_(including_sour)___healthy": _healthy_entry(
        "Cherry",
        "No disease treatment needed. Continue balanced irrigation, annual dormant pruning, and periodic monitoring for fungal spots or insect pests.",
        "UC_IPM",
    ),

    # --- Corn / Maize (4) ---
    "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot": {
        "description": "A major foliar fungal disease of maize caused by Cercospora zeae-maydis, favored by warm, humid conditions and extended leaf wetness.",
        "symptoms": "Long, narrow, rectangular tan-to-gray lesions bounded cleanly by leaf veins; severe infections cause lesions to merge and blight whole leaves.",
        "causes": "Fungus Cercospora zeae-maydis surviving in corn residue left on the soil surface from previous seasons.",
        "prevention": [
            "Plant hybrids with strong resistance ratings to gray leaf spot.",
            "Rotate maize with non-host crops (such as soybean or legumes).",
            "Manage infected crop residue appropriately to speed decomposition.",
        ],
        "management": "Scout lower leaves before tasseling in humid seasons. Consult local agricultural extension guidance to decide if intervention is economically justified for the growth stage.",
        "source": SOURCES["PURDUE"],
    },
    "Corn_(maize)___Common_rust_": {
        "description": "A fungal disease of maize caused by Puccinia sorghi that produces powdery reddish-brown pustules on leaves during cool-to-mild, humid weather.",
        "symptoms": "Small, oval, cinnamon-brown to reddish pustules scattered on both upper and lower leaf surfaces; pustules turn dark brown or black later in the season.",
        "causes": "Windborne spores of Puccinia sorghi carried from warmer growing regions; favors cool temperatures (16–23°C) and high humidity.",
        "prevention": [
            "Select maize hybrids with genetic resistance to common rust.",
            "Plant early where locally recommended so crops mature ahead of peak rust buildup.",
            "Monitor sweet corn and late-planted fields closely.",
        ],
        "management": "In many field corn crops, common rust causes limited loss unless severe before grain fill. Seek local extension advice before considering any spray program.",
        "source": SOURCES["UMN"],
    },
    "Corn_(maize)___Northern_Leaf_Blight": {
        "description": "A foliar fungal disease of maize caused by Exserohilum turcicum capable of reducing photosynthetic leaf area during humid, moderate-temperature seasons.",
        "symptoms": "Long, cigar-shaped (elliptical) gray-green to tan lesions (2.5–15 cm long) parallel to leaf veins, often starting on lower leaves.",
        "causes": "Fungus Exserohilum turcicum overwintering in corn crop debris and splashing onto lower leaves via rain.",
        "prevention": [
            "Choose resistant maize hybrids.",
            "Practice at least a 1–2 year crop rotation away from corn.",
            "Reduce surface residue of heavily infected previous corn crops.",
        ],
        "management": "Monitor lesion progression from lower to upper canopy around silking. Consult local extension specialists to evaluate economic thresholds before treatment.",
        "source": SOURCES["PURDUE"],
    },
    "Corn_(maize)___healthy": _healthy_entry(
        "Corn (maize)",
        "No disease treatment needed. Maintain weed control, balanced fertilization based on soil tests, and scout lower leaves during humid weather.",
        "PURDUE",
    ),

    # --- Grape (4) ---
    "Grape___Black_rot": {
        "description": "A destructive fungal disease of grape caused by Guignardia bidwellii attacking leaves, shoots, and berries in warm, humid climates.",
        "symptoms": "Small reddish-brown circular leaf spots with dark borders and tiny black fungal fruiting bodies; infected berries shrivel into hard black 'mummies'.",
        "causes": "Fungus overwintering in mummified berries and infected canes, spreading via rain splash during spring and summer.",
        "prevention": [
            "Remove all mummified berries and infected canes during winter pruning.",
            "Train and prune vines for good sunlight and air movement.",
            "Control weeds beneath vines to reduce canopy humidity.",
        ],
        "management": "Thorough vineyard sanitation is essential before budbreak. For ongoing pressure, consult a local viticulture extension officer for approved seasonal protection.",
        "source": SOURCES["PSU"],
    },
    "Grape___Esca_(Black_Measles)": {
        "description": "A complex fungal trunk disease of grapevines (associated with fungi such as Phaeomoniella chlamydospora and Phaeoacremonium spp.) causing foliar streaking and wood decay.",
        "symptoms": "Interveinal yellow or reddish-brown scorching between green leaf veins ('tiger-stripe' pattern); small dark speckles may appear on berries.",
        "causes": "Trunk-infecting fungi entering primarily through large pruning wounds and progressing internally over years.",
        "prevention": [
            "Prune during dry weather when possible and avoid making unnecessarily large wounds.",
            "Remove and destroy dead vines or severely affected wood away from the vineyard.",
            "Sanitize pruning tools between infected and healthy vines.",
        ],
        "management": "There is no simple foliar cure for internal trunk infections. Focus on vineyard sanitation, protecting pruning wounds, and replacing severely declining vines when advised by extension specialists.",
        "source": SOURCES["UC_IPM"],
    },
    "Grape___Leaf_blight_(Isariopsis_Leaf_Spot)": {
        "description": "A fungal leaf-spot disease of grape (Pseudocercospora vitis) that weakens vines mainly later in the season under warm, wet conditions.",
        "symptoms": "Irregular dark brown to black spots with yellowish halos on mature leaves; heavy infection can cause premature defoliation.",
        "causes": "Fungus surviving on fallen infected grape leaves and spreading by rain splash and wind during humid weather.",
        "prevention": [
            "Rake and destroy fallen leaves after harvest.",
            "Maintain open vine canopies via shoot positioning and pruning.",
            "Avoid overhead watering.",
        ],
        "management": "Keep vines healthy and manage canopy moisture. Consult local viticulture extension guidance if severe early defoliation occurs.",
        "source": SOURCES["CORNELL"],
    },
    "Grape___healthy": _healthy_entry(
        "Grape",
        "No disease treatment needed. Keep canopies well-aerated, remove old mummified clusters during dormant pruning, and monitor foliage after rain.",
        "PSU",
    ),

    # --- Orange (1) ---
    "Orange___Haunglongbing_(Citrus_greening)": {
        "description": "Huanglongbing (HLB, citrus greening) is a serious bacterial disease of citrus associated with Candidatus Liberibacter spp. and transmitted by psyllid insect vectors.",
        "symptoms": "Asymmetrical blotchy yellowing/mottling across leaves (not uniform across the midrib), yellow shoots, stunted growth, and small, lopsided, bitter fruit.",
        "causes": "Phloem-limited bacteria spread primarily by the Asian citrus psyllid (and African citrus psyllid) or infected propagation material.",
        "prevention": [
            "Plant only certified disease-free citrus nursery stock.",
            "Monitor and manage psyllid vector populations following regional extension advisories.",
            "Never move uncertified citrus cuttings or plants across regions.",
        ],
        "management": "There is currently no known cure for HLB. If you suspect citrus greening, contact your local agricultural extension department or plant health authority immediately for official diagnostic confirmation and quarantine guidance.",
        "source": SOURCES["UF_IFAS"],
    },

    # --- Peach (2) ---
    "Peach___Bacterial_spot": {
        "description": "A bacterial disease of stone fruits caused by Xanthomonas arboricola pv. pruni causing leaf spots, shot-holing, and fruit blemishes.",
        "symptoms": "Small angular water-soaked spots that turn purple-brown and may drop out leaving ragged 'shot holes'; leaves can turn yellow and drop early.",
        "causes": "Bacteria overwintering in twig lesions and buds, spread by wind-driven rain and favored by warm, humid, breezy weather.",
        "prevention": [
            "Plant cultivars less susceptible to bacterial spot.",
            "Avoid planting in poorly drained or overly wind-exposed sites.",
            "Prune for good airflow and avoid excessive nitrogen fertilization.",
        ],
        "management": "Sanitation, resistant cultivars, and proper pruning reduce severity. Contact your local extension office for region-specific stone fruit management programs.",
        "source": SOURCES["PSU"],
    },
    "Peach___healthy": _healthy_entry(
        "Peach",
        "No disease treatment needed. Continue annual pruning for an open center canopy and scout regularly during warm, rainy weather.",
        "PSU",
    ),

    # --- Bell Pepper (2) ---
    "Pepper,_bell___Bacterial_spot": {
        "description": "A widespread bacterial disease of pepper caused by Xanthomonas species leading to leaf spotting, defoliation, and scabby fruit lesions.",
        "symptoms": "Small water-soaked spots turning brown with dark margins or yellow halos on leaves; spots can coalesce, causing yellowing and leaf drop.",
        "causes": "Seedborne or debris-borne bacteria spread rapidly by rain splash, overhead irrigation, and handling wet plants.",
        "prevention": [
            "Use certified disease-free seed and healthy transplants; choose resistant varieties where available.",
            "Rotate peppers out of fields with solanaceous crops (tomato, pepper, eggplant) for 2–3 years.",
            "Water at soil level (drip irrigation) and avoid working in fields when foliage is wet.",
        ],
        "management": "Remove severely infected plant debris after harvest and minimize splash dispersal. Consult local extension specialists if disease develops early in the season.",
        "source": SOURCES["CORNELL"],
    },
    "Pepper,_bell___healthy": _healthy_entry(
        "Pepper (bell)",
        "No disease treatment needed. Continue drip/base watering, crop rotation, and weekly inspection of leaves and fruit.",
        "CORNELL",
    ),

    # --- Potato (3) ---
    "Potato___Early_blight": {
        "description": "A common fungal disease of potato caused by Alternaria solani that typically appears first on older, lower leaves.",
        "symptoms": "Dark brown to black spots with distinctive concentric rings ('target-spot' pattern), often surrounded by a yellow halo.",
        "causes": "Fungus Alternaria solani overwintering in soil and infected plant debris, favored by warm weather, alternating wet/dry cycles, and plant stress.",
        "prevention": [
            "Practice a 2–3 year rotation away from potato and tomato crops.",
            "Maintain adequate plant nutrition and steady soil moisture to avoid stress.",
            "Remove infected vines after harvest and use certified seed tubers.",
        ],
        "management": "Reduce stress, irrigate carefully to minimize leaf wetness, and follow local extension guidance for monitoring and protecting foliage if needed.",
        "source": SOURCES["NDSU"],
    },
    "Potato___Late_blight": {
        "description": "A fast-moving, destructive disease of potato and tomato caused by the oomycete Phytophthora infestans, capable of rapid spread during cool, wet weather.",
        "symptoms": "Large, irregular pale-green to dark brown water-soaked blotches on leaves, often with fuzzy white growth on leaf undersides in humid conditions.",
        "causes": "Phytophthora infestans surviving in infected tubers or volunteer plants and dispersing rapidly via windborne spores.",
        "prevention": [
            "Plant certified disease-free seed tubers and resistant cultivars.",
            "Destroy volunteer potato plants and cull piles promptly.",
            "Space plants for airflow and avoid overhead irrigation late in the day.",
        ],
        "management": "Because late blight spreads rapidly, isolate or remove infected foliage promptly and contact local agricultural extension services immediately for urgent regional management advice.",
        "source": SOURCES["CORNELL"],
    },
    "Potato___healthy": _healthy_entry(
        "Potato",
        "No disease treatment needed. Continue hilling, balanced watering, and routine scouting for early or late blight during humid spells.",
        "NDSU",
    ),

    # --- Raspberry (1) ---
    "Raspberry___healthy": _healthy_entry(
        "Raspberry",
        "No disease treatment needed. Maintain good cane thinning for airflow, avoid overhead watering, and remove spent fruiting canes after harvest.",
        "UMN",
    ),

    # --- Soybean (1) ---
    "Soybean___healthy": _healthy_entry(
        "Soybean",
        "No disease treatment needed. Practice crop rotation, scout for foliar spots or insect pests during reproductive stages, and maintain soil health.",
        "UMN",
    ),

    # --- Squash (1) ---
    "Squash___Powdery_mildew": {
        "description": "A very common fungal disease of squash and cucurbits caused mainly by Podosphaera xanthii that reduces leaf vigor and fruit quality.",
        "symptoms": "White, powdery patches on upper and lower leaf surfaces and stems; affected leaves eventually yellow, dry out, and collapse.",
        "causes": "Windborne fungal spores thriving under warm days, high humidity, and shaded canopies.",
        "prevention": [
            "Select powdery-mildew-resistant squash cultivars.",
            "Space plants generously for sunlight and air movement.",
            "Remove heavily infected older leaves and clear crop debris after harvest.",
        ],
        "management": "Good airflow and resistant varieties greatly slow spread. If infection threatens yield early, consult local extension guidance for approved low-impact or conventional options.",
        "source": SOURCES["CORNELL"],
    },

    # --- Strawberry (2) ---
    "Strawberry___Leaf_scorch": {
        "description": "A fungal foliar disease of strawberry caused by Diplocarpon earliana that can weaken plants and lower vigor over multiple seasons.",
        "symptoms": "Numerous small, irregular dark purple-to-red blotches on upper leaf surfaces; spots coalesce so leaves look dry, curled, and scorched.",
        "causes": "Fungus overwintering in infected strawberry leaves and spreading via splashing rain and overhead irrigation.",
        "prevention": [
            "Start beds with certified disease-free plants and tolerant cultivars.",
            "Renovate strawberry beds after harvest and remove older, diseased foliage.",
            "Use drip irrigation and maintain open row spacing.",
        ],
        "management": "Sanitation and airflow minimize leaf scorch pressure. Consult your local extension office if repeated severe defoliation reduces runner or fruit vigor.",
        "source": SOURCES["UMN"],
    },
    "Strawberry___healthy": _healthy_entry(
        "Strawberry",
        "No disease treatment needed. Water at the base, mulch lightly to prevent soil splash, and clear old leaves after harvest.",
        "UMN",
    ),

    # --- Tomato (10) ---
    "Tomato___Bacterial_spot": {
        "description": "A bacterial disease of tomato caused by Xanthomonas spp. producing spots on leaves, stems, and fruit during warm, wet weather.",
        "symptoms": "Small dark, water-soaked greasy spots on leaves that turn dark brown with yellow halos; edges may dry and look tattered.",
        "causes": "Bacteria entering via seeds, transplants, or infected residue and spreading via rain splash, overhead watering, and tools.",
        "prevention": [
            "Use certified disease-free seeds and healthy transplants.",
            "Rotate out of tomatoes and peppers for 2–3 years.",
            "Mulch soil to prevent splash, stake/prune plants for airflow, and avoid handling wet plants.",
        ],
        "management": "Remove severely affected lower leaves carefully and clean tools. Ask local extension specialists for locally recommended management practices if outbreaks occur early.",
        "source": SOURCES["CORNELL"],
    },
    "Tomato___Early_blight": {
        "description": "A frequent fungal disease of tomato caused by Alternaria solani that starts on older bottom leaves and moves upward in humid conditions.",
        "symptoms": "Brown-to-black circular leaf spots showing concentric rings ('bull's-eye' pattern), surrounded by yellowing tissue.",
        "causes": "Fungus surviving in crop debris and soil; splashes onto lower foliage during watering or rain.",
        "prevention": [
            "Stake or cage plants and prune lower leaves to keep foliage off the soil.",
            "Apply clean organic mulch beneath plants to block soil splash.",
            "Rotate crops away from tomato/potato for 2–3 years and water at soil level.",
        ],
        "management": "Remove spotted lower leaves promptly (dispose away from compost if possible) and keep plants evenly watered and nourished. Consult local extension resources if spread accelerates.",
        "source": SOURCES["UMN"],
    },
    "Tomato___Late_blight": {
        "description": "A serious, rapidly spreading oomycete disease of tomato caused by Phytophthora infestans, most severe during cool, wet, humid weather.",
        "symptoms": "Large, irregular water-soaked gray-green or brown blotches on leaves and stems; white fuzzy growth may form on leaf undersides during high humidity.",
        "causes": "Phytophthora infestans spores spread quickly by wind and rain from infected tomato or potato plants.",
        "prevention": [
            "Choose resistant tomato varieties where available.",
            "Avoid overhead irrigation and space plants for fast drying.",
            "Inspect tomato and nearby potato plants regularly during cool, wet spells.",
        ],
        "management": "Promptly bag and remove infected plant material to stop spore spread, avoid composting diseased debris, and notify or consult local agricultural extension specialists right away.",
        "source": SOURCES["CORNELL"],
    },
    "Tomato___Leaf_Mold": {
        "description": "A fungal disease caused by Passalora fulva (formerly Fulvia fulva), most problematic in high-humidity greenhouses, high tunnels, and crowded outdoor plantings.",
        "symptoms": "Pale green to yellow patches on upper leaf surfaces, matched by velvety olive-green to grayish-purple mold growth on the leaf undersides.",
        "causes": "High relative humidity (above ~85%) and poor airflow around dense tomato foliage.",
        "prevention": [
            "Select leaf-mold-resistant tomato varieties (especially for protected cultivation).",
            "Ventilate greenhouses/polyhouses well and increase plant spacing.",
            "Water at the root zone in the morning so humidity drops by evening.",
        ],
        "management": "Lowering canopy humidity and improving air movement are the most effective controls. Remove heavily affected leaves and clean structures thoroughly between crops.",
        "source": SOURCES["UMN"],
    },
    "Tomato___Septoria_leaf_spot": {
        "description": "A common fungal foliar disease caused by Septoria lycopersici affecting older tomato leaves after fruit set.",
        "symptoms": "Numerous small, circular spots with dark brown borders and light gray or tan centers containing tiny black specks; leaves turn yellow and drop.",
        "causes": "Fungus overwintering on infected tomato debris and weeds, splashed upward by rain or overhead watering.",
        "prevention": [
            "Remove all tomato debris at season's end and practice 2–3 year crop rotation.",
            "Mulch the soil surface and stake plants to lift foliage off the ground.",
            "Water at the base rather than overhead.",
        ],
        "management": "Pick off and discard affected lower leaves as they appear, sanitize stakes/cages, and follow local extension advice if infection threatens upper foliage.",
        "source": SOURCES["UMN"],
    },
    "Tomato___Spider_mites Two-spotted_spider_mite": {
        "description": "Damage caused by tiny sap-feeding two-spotted spider mites (Tetranychus urticae), which multiply quickly in hot, dry, dusty conditions.",
        "symptoms": "Fine yellow or pale stippling/speckling on upper leaf surfaces, bronzed/dry leaves, and delicate silky webbing on undersides or shoot tips.",
        "causes": "Mite outbreaks favored by hot, dry weather, dust, and broad-spectrum sprays that remove natural predators.",
        "prevention": [
            "Keep plants evenly watered to reduce heat and drought stress.",
            "Avoid unnecessary broad-spectrum insecticides that kill predatory mites.",
            "Control dust and weeds around garden or field borders.",
        ],
        "management": "Inspect leaf undersides with a hand lens; a gentle water spray on foliage undersides can dislodge small populations. For persistent outbreaks, consult local IPM/extension advice for predator-friendly controls.",
        "source": SOURCES["UC_IPM"],
    },
    "Tomato___Target_Spot": {
        "description": "A fungal disease of tomato caused by Corynespora cassiicola affecting foliage, stems, and fruit in warm, humid climates.",
        "symptoms": "Small pinpoint brown spots enlarging into circular lesions with faint concentric rings and yellow margins; severe infection causes leaf drop.",
        "causes": "Fungus surviving on crop debris and spreading during warm, wet, humid conditions.",
        "prevention": [
            "Space plants generously and prune lower foliage for airflow.",
            "Remove infected crop residue after harvest and rotate crops.",
            "Use drip irrigation to keep foliage dry.",
        ],
        "management": "Focus on airflow, residue cleanup, and moisture reduction. Contact local agricultural extension specialists if target spot spreads rapidly during fruiting.",
        "source": SOURCES["UF_IFAS"],
    },
    "Tomato___Tomato_Yellow_Leaf_Curl_Virus": {
        "description": "A destructive viral disease (TYLCV) transmitted by whiteflies that stunts tomato plants and sharply reduces fruit set.",
        "symptoms": "Severe upward curling and cupping of leaves, yellowing along leaf edges and between veins, dwarfed/bushy growth, and flower drop.",
        "causes": "Virus spread exclusively by the silverleaf/sweetpotato whitefly (Bemisia tabaci), not by soil or casual touching.",
        "prevention": [
            "Use TYLCV-resistant tomato hybrids.",
            "Control whitefly entry in nurseries using fine insect-proof netting.",
            "Remove weeds that host whiteflies around fields and plant clean transplants.",
        ],
        "management": "Infected plants cannot be cured. Promptly bag and remove symptomatic plants to limit viral reservoirs and consult local extension experts on whitefly vector management.",
        "source": SOURCES["UF_IFAS"],
    },
    "Tomato___Tomato_mosaic_virus": {
        "description": "A highly stable viral disease (ToMV) transmitted primarily by contaminated hands, tools, seed, and plant debris.",
        "symptoms": "Light- and dark-green mottled or mosaic patterns on leaves, leaf narrowing/distortion ('shoestring' look), and stunted growth.",
        "causes": "Mechanically transmitted virus capable of surviving on tools, clothing, and dry plant tissue for extended periods.",
        "prevention": [
            "Buy certified disease-free seed and resistant tomato varieties.",
            "Wash hands thoroughly with soap and water and disinfect tools before handling plants.",
            "Avoid using tobacco products near tomato seedlings or fields.",
        ],
        "management": "There is no chemical cure for viral infections. Remove and discard infected plants promptly (do not compost), and sanitize tools and stakes carefully.",
        "source": SOURCES["UMN"],
    },
    "Tomato___healthy": _healthy_entry(
        "Tomato",
        "No disease treatment needed. Keep plants staked, mulched, watered at the base, and scout weekly for spots, curling, or underside pests.",
        "UMN",
    ),
}


def get_disease_info(raw_label: str) -> dict:
    """Return reference information dict for a given PlantVillage class raw_label."""
    info = DISEASE_INFO.get(str(raw_label).strip())
    if info is not None:
        return info
    return {
        "description": "Predicted by the trained ResNet50 PlantVillage model from your uploaded leaf image.",
        "symptoms": "Please inspect the leaf closely for spots, discoloration, lesions, mold, or curling.",
        "causes": "No reference entry was found for this class label.",
        "prevention": [
            "Maintain airflow, avoid overhead watering, and remove severely damaged foliage.",
        ],
        "management": "Consult a local agricultural extension officer or plant clinic for verified diagnosis.",
        "source": SOURCES["UMN"],
    }
