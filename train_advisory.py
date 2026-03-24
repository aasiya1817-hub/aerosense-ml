import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, classification_report
import joblib
import os
import glob
import warnings
warnings.filterwarnings("ignore")

print()
print("╔══════════════════════════════════════════════════════════════╗")
print("║   AeroSense Intelligent Advisory System — Model Training     ║")
print("║   Real Kaggle India Weather + Crop Nutrient Dataset          ║")
print("╚══════════════════════════════════════════════════════════════╝")
print()

# ══════════════════════════════════════════════════════════
# ADVISORY INTELLIGENCE MAP
# Professional, expert-level advice for each condition
# ══════════════════════════════════════════════════════════

ADVISORY_INTELLIGENCE = {

  "farmer": {
    "avoid_fieldwork": {
      "status":   "CRITICAL — Thermal Stress Alert",
      "severity": "critical",
      "summary":  "Atmospheric thermal index has exceeded safe thresholds for agricultural field operations.",
      "details":  "Surface temperatures above 40°C combined with low relative humidity create dangerously high evapotranspiration rates. Continued field exposure risks heat stroke for workers and accelerated moisture loss in topsoil, compromising root zone integrity.",
      "actions": [
        "Suspend all field operations between 09:00–17:00 IST immediately",
        "Activate emergency drip irrigation to maintain critical soil moisture above 40%",
        "Apply reflective mulching (silver polyethylene) on exposed crop beds",
        "Monitor livestock water intake — increase supply by 30–40%",
        "Deploy shade nets (50% shade factor) over sensitive crops",
        "Schedule all heavy fieldwork in pre-dawn hours (04:00–07:00 IST)"
      ],
      "insight": "Historical IMD data indicates that yield losses of 15–40% are recorded when field operations continue uninterrupted during thermal stress events exceeding 3 consecutive days."
    },
    "flood_risk_crops": {
      "status":   "HIGH ALERT — Excess Moisture & Flood Risk",
      "severity": "high",
      "summary":  "Precipitation levels have surpassed safe absorption thresholds for most soil profiles.",
      "details":  "Sustained rainfall above 80mm/day saturates the vadose zone, cutting off aerobic respiration in root systems within 24–48 hours. Anaerobic soil conditions accelerate fungal pathogen proliferation, particularly Pythium and Phytophthora species.",
      "actions": [
        "Open all field drainage channels — clear blockages immediately",
        "Postpone any pending sowing or transplanting operations",
        "Apply systemic fungicide (Metalaxyl-M) as preventive measure on standing crops",
        "Elevate seedling trays and nursery beds above ground level",
        "Document waterlogged areas for post-flood soil health assessment",
        "Contact nearest Krishi Vigyan Kendra for emergency crop advisory"
      ],
      "insight": "Crops standing in waterlogged conditions for more than 48 hours show irreversible yield damage. Immediate drainage intervention within 12 hours is the critical window."
    },
    "good_for_sowing": {
      "status":   "OPTIMAL — Ideal Sowing Window Active",
      "severity": "good",
      "summary":  "Current atmospheric and soil moisture conditions present an optimal sowing window.",
      "details":  "Moderate rainfall combined with high humidity creates ideal germination conditions. Soil moisture in the 60–80% field capacity range promotes rapid seed imbibition and uniform germination rates across most Kharif crop varieties.",
      "actions": [
        "Initiate sowing operations for Kharif crops — paddy, soybean, cotton, maize",
        "Seed treatment with Trichoderma viride (4g/kg seed) recommended before sowing",
        "Maintain row spacing as per variety recommendation to optimize canopy development",
        "Apply basal dose of DAP fertilizer at recommended rates post-sowing",
        "Ensure drainage infrastructure is functional before sowing in low-lying fields",
        "Monitor for early pest incidence — aphids and stem borers are active in humid conditions"
      ],
      "insight": "Monsoon sowing windows typically last 5–7 days. Delayed sowing beyond this window reduces yield potential by 8–12% per week due to shortened growing season."
    },
    "ideal_conditions": {
      "status":   "FAVORABLE — Optimal Agricultural Conditions",
      "severity": "good",
      "summary":  "Prevailing weather parameters are within optimal range for most Rabi crop operations.",
      "details":  "Cool temperatures, moderate humidity, and stable atmospheric pressure create ideal conditions for vegetative growth, fertilizer application, and pest management operations.",
      "actions": [
        "Proceed with all planned field operations — plowing, irrigation, harvesting",
        "Apply top-dressing nitrogen fertilizers for maximum uptake efficiency",
        "Ideal conditions for pesticide spraying — low wind, no rain forecast",
        "Conduct soil testing and pH correction if planned",
        "Schedule crop scouting for pest and disease monitoring",
        "Harvest mature crops at recommended moisture content"
      ],
      "insight": "Mild weather conditions reduce crop water requirement by 20–30%, presenting an opportunity for optimized irrigation scheduling and significant water conservation."
    },
    "frost_risk": {
      "status":   "WARNING — Sub-Zero Frost Risk Detected",
      "severity": "high",
      "summary":  "Temperature drop below critical threshold poses frost damage risk to sensitive crops.",
      "details":  "When ambient temperature falls below 4°C, ice crystal formation in plant cell vacuoles causes irreversible cellular damage. Crops in vegetative and flowering stages are most vulnerable. Frost damage is often invisible until 24–48 hours post-event.",
      "actions": [
        "Light irrigation before nightfall — wet soil retains 3–4°C more heat than dry",
        "Cover sensitive crops with polythene sheets or crop covers before sunset",
        "Smoke generation in fields can elevate local temperature by 2–3°C",
        "Avoid applying nitrogenous fertilizers — increases frost susceptibility",
        "Harvest any mature produce immediately before frost onset",
        "Check IMD frost forecast at agromet.imd.gov.in for 48-hour outlook"
      ],
      "insight": "A single frost event of 2–3 hours duration can cause 60–100% crop loss in unprotected vegetables, flowers, and young fruit orchards."
    },
    "monitor_conditions": {
      "status":   "ADVISORY — Dynamic Conditions Require Monitoring",
      "severity": "medium",
      "summary":  "Weather parameters are transitional. Conditions may shift within 12–24 hours.",
      "details":  "Current data indicates moderate variability in temperature and humidity patterns. While immediate risk is low, rapid changes in wind patterns or pressure systems could alter agricultural risk profile significantly.",
      "actions": [
        "Continue routine field operations with standard precautions",
        "Check IMD district-level weather forecast every 6 hours",
        "Ensure irrigation systems are operational and ready for adjustment",
        "Keep post-harvest produce under covered storage as precaution",
        "Maintain field drainage channels in clear condition",
        "Delay any chemical applications until weather stabilizes"
      ],
      "insight": "Transitional weather periods account for 30% of all unplanned crop losses. Proactive monitoring during these windows is critical for loss prevention."
    }
  },

  "civil": {
    "heat_stress_workers": {
      "status":   "CRITICAL — Occupational Heat Stress Alert",
      "severity": "critical",
      "summary":  "Wet Bulb Globe Temperature (WBGT) exceeds NIOSH safety thresholds for outdoor construction.",
      "details":  "At current temperature and humidity levels, the WBGT index exceeds 32°C — the internationally recognized threshold for mandatory work-rest cycles. Continuous exposure risks heat exhaustion and heat stroke in unacclimatized workers within 45–90 minutes.",
      "actions": [
        "Implement mandatory work-rest schedule: 45 min work / 15 min shade rest",
        "Halt all high-exertion tasks (concrete pouring, excavation) between 11:00–15:00 IST",
        "Deploy shading structures at all active work stations",
        "Increase water supply to 1 litre per worker per hour — electrolyte supplements recommended",
        "Assign safety officer to monitor for heat illness symptoms continuously",
        "Postpone concrete laying work — extreme heat compromises curing quality and compressive strength"
      ],
      "insight": "Concrete poured above 35°C ambient temperature loses 10–15% of its 28-day compressive strength due to accelerated hydration and increased water-cement ratio requirements."
    },
    "halt_operations": {
      "status":   "CRITICAL — Structural Safety Risk — Halt All Operations",
      "severity": "critical",
      "summary":  "Wind speed and precipitation levels exceed safe operational limits for active construction sites.",
      "details":  "Wind gusts above 45 km/h create significant load on scaffolding structures and temporarily erected formwork. Concurrent rainfall reduces soil bearing capacity, increasing foundation settlement risk and slope instability in excavated sections.",
      "actions": [
        "Issue site-wide work stoppage order immediately",
        "Secure all scaffolding with additional cross-bracing and storm anchors",
        "Remove or tie down all unsecured materials — sheets, boards, lightweight equipment",
        "Evacuate workers from elevated structures, cranes, and scaffolding above 10m",
        "Cover all open concrete pours and freshly laid masonry with waterproof sheets",
        "Inspect all temporary structures post-event before resuming operations"
      ],
      "insight": "IS 875 (Part 3) — Wind Loads on Buildings and Structures — mandates cessation of crane operations when wind speed exceeds 50 km/h and scaffolding inspection after every storm event."
    },
    "limited_operations": {
      "status":   "ADVISORY — Reduced Capacity Operations",
      "severity": "medium",
      "summary":  "Weather conditions permit limited operations with enhanced safety protocols.",
      "details":  "Moderate precipitation and wind levels require selective activity management. Ground-level and indoor activities can proceed normally, while elevated and exposed operations require additional precautions.",
      "actions": [
        "Continue indoor and ground-level operations normally",
        "Restrict crane and hoist operations — get supervisor approval before each lift",
        "Apply anti-slip coatings on access ramps and scaffolding walkways",
        "Increase structural inspection frequency — check scaffolding every 2 hours",
        "Defer electrical work in exposed areas until precipitation subsides",
        "Ensure all drainage sumps at excavation sites are functioning"
      ],
      "insight": "Moderate rain increases workplace accident probability by 23% on active construction sites. Proactive surface management reduces incident risk by 60%."
    },
    "safety_precautions": {
      "status":   "CAUTION — Reduced Visibility Operations",
      "severity": "medium",
      "summary":  "Atmospheric visibility below 4km requires enhanced safety measures at site.",
      "details":  "Low visibility conditions create hazards for equipment operators, vehicle movements, and worker coordination. Heavy machinery operations under reduced visibility are a primary cause of site accidents.",
      "actions": [
        "Equip all workers with high-visibility vests — mandatory during low visibility",
        "Reduce all vehicle and machinery movement speed by 50%",
        "Activate all site warning lights and boundary markers",
        "Suspend crane operations until visibility exceeds 500m",
        "Implement verbal and radio check-in protocols for all operators",
        "Post additional flagmen at all vehicle entry and exit points"
      ],
      "insight": "OSHA data indicates that visibility-related incidents account for 18% of all heavy equipment accidents on construction sites globally."
    },
    "normal_operations": {
      "status":   "CLEAR — Optimal Construction Conditions",
      "severity": "good",
      "summary":  "All weather parameters are within ideal range for construction activities.",
      "details":  "Current conditions support maximum operational efficiency across all construction disciplines — structural work, concrete operations, surveying, and outdoor MEP installations.",
      "actions": [
        "All operations can proceed at full capacity",
        "Ideal conditions for concrete pours — ensure water-cement ratio compliance",
        "Conduct tower crane and elevated operations with standard safety protocols",
        "Optimal window for external waterproofing and surface treatment applications",
        "Schedule high-precision surveying and alignment work",
        "Maximize productivity — clear weather windows are valuable on long-duration projects"
      ],
      "insight": "Optimal weather conditions reduce construction project delays by 15–20% and improve material quality outcomes, particularly for concrete and masonry work."
    }
  },

  "event": {
    "cancel_outdoor": {
      "status":   "CRITICAL — Outdoor Event Not Viable",
      "severity": "critical",
      "summary":  "Current atmospheric conditions make outdoor events operationally unsafe and legally inadvisable.",
      "details":  "Extreme weather conditions create multiple concurrent risks: structural failure of temporary structures (tents, stages), electrical hazards from water ingress, crowd panic risk, and potential liability exposure under event safety regulations.",
      "actions": [
        "Activate force majeure clause — notify all vendors and attendees immediately",
        "Shift to indoor venue if capacity permits — begin logistical coordination now",
        "Coordinate with local administration for official weather advisory documentation",
        "Secure all erected structures — stage, lighting rigs, sound towers",
        "Issue official cancellation/postponement communication with clear rebooking policy",
        "Review event insurance policy for weather-related claim eligibility"
      ],
      "insight": "Industry data shows that outdoor events held during weather warnings face 3x higher incident rates and significant reputational and financial liability exposure."
    },
    "contingency_needed": {
      "status":   "ADVISORY — Activate Contingency Protocols",
      "severity": "medium",
      "summary":  "Marginal conditions require contingency infrastructure to be activated.",
      "details":  "Current weather parameters are borderline — the event can proceed with enhanced infrastructure and response protocols. Key risks include crowd comfort degradation, equipment protection, and rapid condition deterioration.",
      "actions": [
        "Deploy additional waterproof canopy coverage for 100% of audience capacity",
        "Pre-position rapid-response weather protection teams at all zones",
        "Brief all vendors and crew on weather contingency protocols",
        "Install additional ground drainage to prevent surface water accumulation",
        "Prepare indoor backup space — brief venue staff for rapid crowd migration",
        "Monitor IMD radar every 30 minutes and appoint weather watch officer"
      ],
      "insight": "Events with pre-deployed contingency infrastructure report 70% higher attendee satisfaction scores during adverse weather compared to events without contingency planning."
    },
    "perfect_outdoor": {
      "status":   "OPTIMAL — Premium Outdoor Event Conditions",
      "severity": "good",
      "summary":  "Weather parameters are ideal across all comfort and operational metrics.",
      "details":  "Low humidity, moderate temperature, and stable atmospheric pressure create superior conditions for outdoor events. Crowd comfort index is at maximum, equipment performance is optimal, and weather-related risks are negligible.",
      "actions": [
        "Proceed with full outdoor setup — all activities as planned",
        "Optimize open-air sound design — favorable acoustic propagation conditions",
        "Leverage ideal conditions for photography and videography shoots",
        "Maintain standard safety protocols — conditions can shift in 2–3 hours",
        "Crowd comfort index is high — maximize engagement programming",
        "Document weather conditions for post-event reporting and future planning"
      ],
      "insight": "Events conducted in optimal weather conditions report 35% higher attendee ratings and 25% higher repeat attendance intent compared to events in marginal conditions."
    },
    "monitor_closely": {
      "status":   "WATCH — Actively Monitor Conditions",
      "severity": "medium",
      "summary":  "Conditions are acceptable but trending toward deterioration. Active monitoring required.",
      "details":  "Current parameters allow event operations but atmospheric instability indicators suggest potential rapid changes. A proactive monitoring posture is essential to ensure timely response to developing weather situations.",
      "actions": [
        "Proceed with setup and operations under active weather watch protocol",
        "Assign dedicated weather monitoring officer with IMD radar access",
        "Brief all zone managers on escalation procedures and trigger points",
        "Verify all electrical installations meet IP65 or higher waterproofing standard",
        "Confirm crowd evacuation routes are clearly marked and staffed",
        "Establish 30-minute decision checkpoints for real-time go/no-go assessment"
      ],
      "insight": "The 3-hour window before a weather event deteriorates is the critical decision period. Events with monitoring protocols in place respond 4x faster than unprepared events."
    }
  },

  "aviation": {
    "high_risk": {
      "status":   "NO-GO — Flight Operations Suspended",
      "severity": "critical",
      "summary":  "Meteorological conditions exceed safe operating limits across multiple parameters.",
      "details":  "Current analysis indicates significant convective activity, wind shear potential, and reduced visibility — conditions classified as Category 3 or higher under DGCA meteorological minimums. Operations under these conditions carry unacceptable risk profiles.",
      "actions": [
        "Ground all VFR operations immediately — file SIGMET with ATC",
        "IFR operations to assess conditions against applicable minimums per OpSpec",
        "Issue NOTAM for affected routes and airfields",
        "Dispatch to alternate airports may be required — fuel planning accordingly",
        "Cabin crew to brief passengers on weather-related delay protocols",
        "Monitor METAR/TAF updates every 30 minutes for condition improvement"
      ],
      "insight": "ICAO Doc 9817 — Manual on Low-Level Wind Shear — classifies current conditions as requiring mandatory flight crew briefing and route deviation planning."
    },
    "caution": {
      "status":   "CAUTION — Operations with Enhanced Vigilance",
      "severity": "medium",
      "summary":  "Conditions permit operations but require active weather avoidance and enhanced crew alertness.",
      "details":  "Moderate precipitation and reduced visibility require deviation from standard routing in affected areas. Turbulence encounters are probable at lower flight levels. Ground operations require enhanced runway friction assessment.",
      "actions": [
        "File alternate airport in flight plan — fuel reserves per DGCA alternate minima",
        "Request latest PIREP from preceding aircraft on affected routes",
        "Brief crew on icing potential and turbulence avoidance procedures",
        "Increase separation minima from convective cells — minimum 20nm lateral",
        "Ground de-icing/anti-icing equipment to be on standby",
        "Coordinate with Dispatch for real-time weather product updates en-route"
      ],
      "insight": "60% of weather-related aviation incidents occur during approach and landing phases. Enhanced vigilance protocols reduce risk exposure by 45% in caution-category conditions."
    },
    "turbulence_risk": {
      "status":   "ADVISORY — Turbulence Encounter Risk Elevated",
      "severity": "medium",
      "summary":  "Atmospheric pressure gradient and wind patterns indicate moderate-to-severe turbulence zones.",
      "details":  "Rapid pressure changes combined with jet stream proximity create conditions conducive to clear air turbulence (CAT) at cruise altitudes and mechanical turbulence at lower levels. Passenger injury risk is elevated without proper advisories.",
      "actions": [
        "Issue turbulence advisory to crew — fasten seatbelt sign mandatory during cruise",
        "Request ride reports from ATC and adjacent aircraft on sector frequency",
        "Consider flight level adjustments — odd/even altitude changes to find smooth air",
        "Reduce speed to turbulence penetration speed (Va) when entering affected areas",
        "Secure galley equipment and suspend in-flight service during turbulence zones",
        "Document all turbulence encounters in ASR for fleet safety analysis"
      ],
      "insight": "Clear Air Turbulence (CAT) causes 65% of all in-flight turbulence injuries. Early altitude adjustment based on pressure gradient analysis reduces encounter probability by 50%."
    },
    "clear_operations": {
      "status":   "CLEAR — Optimal Flight Operations",
      "severity": "good",
      "summary":  "All meteorological parameters are within optimal range for unrestricted operations.",
      "details":  "Visibility, wind, precipitation, and pressure parameters are all nominal. VMC conditions prevail at all reported altitudes. Ground operations, departures, and arrivals can proceed without weather-related constraints.",
      "actions": [
        "All operations proceed per standard SOPs — no weather restrictions",
        "Optimal conditions for VFR training flights and circuit operations",
        "Fuel loading per standard reserves — no alternate fuel surcharge required",
        "Ground operations at normal efficiency — no de-icing equipment needed",
        "Capitalize on favorable conditions for scheduled maintenance test flights",
        "File direct routes — ATC unlikely to impose weather deviation requirements"
      ],
      "insight": "Optimal meteorological conditions reduce fuel burn by 3–7% through direct routing and reduce ground delay probability by 80% compared to adverse weather operations."
    }
  },

  "fitness": {
    "dangerous_outdoor": {
      "status":   "CRITICAL — Outdoor Physical Activity Contraindicated",
      "severity": "critical",
      "summary":  "Heat stress index exceeds safe thresholds for any outdoor physical exertion.",
      "details":  "Core body temperature during vigorous outdoor exercise in current conditions can reach dangerous levels within 20–30 minutes for unacclimatized individuals. Risk of exercise-induced heat stroke is clinically significant at current thermal parameters.",
      "actions": [
        "Cancel all outdoor training sessions — transition to climate-controlled facilities",
        "For unavoidable outdoor activities: reduce intensity to 50% of normal load",
        "Mandatory hydration: 500ml water 30 min before, 250ml every 15 min during activity",
        "Apply SPF 50+ sunscreen — UV index is critically high under current conditions",
        "Monitor participants for heat exhaustion symptoms: dizziness, nausea, confusion",
        "Have oral rehydration solution (ORS) available at all outdoor venues"
      ],
      "insight": "Exercise in ambient temperatures above 38°C increases core temperature at 3x the normal rate. Clinical heat stroke onset can occur within 20 minutes of vigorous outdoor exertion."
    },
    "indoor_only": {
      "status":   "ADVISORY — Indoor Training Recommended",
      "severity": "high",
      "summary":  "Precipitation and wind conditions make outdoor training hazardous.",
      "details":  "Wet surfaces significantly increase slip and fall risk. Lightning risk during thunderstorms creates life-threatening exposure for outdoor athletes. Wind resistance and wet conditions also reduce training effectiveness.",
      "actions": [
        "Shift all sessions to indoor facilities immediately",
        "If training outdoors is mandatory: avoid open fields, tall trees, and water bodies",
        "Trails and tracks will have significantly reduced traction — injury risk is elevated",
        "Swimming pools and water sports: check for lightning — clear immediately if thunder heard",
        "Running on wet roads: reduce pace by 15–20%, avoid painted surfaces and metal gratings",
        "Post-training: change wet clothing immediately to prevent hypothermia risk"
      ],
      "insight": "Outdoor athletic injuries increase by 40% during precipitation events. Wet surface coefficient of friction drops by 35%, significantly elevating fall and sprain risk."
    },
    "early_morning_only": {
      "status":   "RESTRICTED — Morning Hours Training Window",
      "severity": "medium",
      "summary":  "Heat index allows outdoor training only within the pre-sunrise to 08:00 IST window.",
      "details":  "Afternoon temperatures will breach safe thresholds for sustained outdoor effort. The early morning window (05:00–08:00 IST) offers a viable training period when surface temperatures are 6–10°C below daytime peak.",
      "actions": [
        "Schedule all outdoor sessions before 08:00 IST — strictly enforce cutoff",
        "Moderate intensity only during morning window — avoid high-intensity intervals",
        "Afternoon sessions: shift to gym, yoga, or low-intensity indoor alternatives",
        "Hydration protocol: 1 litre of water per hour of outdoor activity",
        "Wear light-coloured, moisture-wicking technical fabrics only",
        "Acclimatization training recommended for athletes preparing for outdoor competitions"
      ],
      "insight": "Morning training in heat-advisory conditions preserves 85% of intended training load while reducing heat stress exposure by 70% compared to afternoon sessions."
    },
    "ideal_outdoor": {
      "status":   "OPTIMAL — Peak Performance Conditions",
      "severity": "good",
      "summary":  "Environmental parameters are optimal for all outdoor athletic activities.",
      "details":  "Current temperature, humidity, and wind speed create ideal conditions for peak athletic performance. Thermoregulation efficiency is at maximum, allowing athletes to sustain higher intensities with lower physiological cost.",
      "actions": [
        "All outdoor activities proceed at full planned intensity",
        "Ideal conditions for VO2max testing, time trials, and performance benchmarking",
        "Outdoor endurance training will yield superior cardiovascular adaptation",
        "Optimize session timing — conditions are stable and unlikely to deteriorate rapidly",
        "Standard hydration protocols are sufficient — 250ml per 20 min of activity",
        "Document performance metrics — ideal conditions provide reliable benchmark data"
      ],
      "insight": "Research shows that athletes perform 4–8% better in optimal ambient conditions (18–22°C, humidity 40–60%) compared to average training conditions."
    },
    "moderate_caution": {
      "status":   "ADVISORY — Standard Precautions Apply",
      "severity": "medium",
      "summary":  "Conditions are acceptable for outdoor training with standard heat and hydration protocols.",
      "details":  "Weather parameters are within acceptable range but not optimal. Moderate adjustments to training intensity and duration are advisable to account for slightly elevated environmental load.",
      "actions": [
        "Outdoor activities can proceed — reduce intensity by 10–15% from planned load",
        "Increase hydration frequency — every 15 minutes during sustained activity",
        "Warm-up duration should be reduced in humid conditions to preserve energy reserves",
        "Monitor RPE (Rate of Perceived Exertion) — target 1–2 points below normal maximum",
        "Cool-down in shaded areas — avoid direct sun exposure post-exercise",
        "Athletes with cardiovascular conditions should consult trainer before proceeding"
      ],
      "insight": "Training load management in sub-optimal conditions reduces overtraining risk by 30% while maintaining 90% of physiological training stimulus."
    }
  },

  "logistics": {
    "high_delay_risk": {
      "status":   "CRITICAL — Major Disruption Expected",
      "severity": "critical",
      "summary":  "Weather conditions will cause significant disruption to logistics and supply chain operations.",
      "details":  "Reduced visibility, wet road surfaces, and potential flooding create cascading delays across all transport modes. Road freight will experience 40–70% delay probability. Port and airport operations may face partial or full suspension.",
      "actions": [
        "Activate contingency routing — identify alternate highway corridors immediately",
        "Issue real-time delay advisories to all consignees and shipper clients",
        "Defer non-urgent shipments — prioritize time-critical and perishable cargo",
        "Increase following distance protocols: minimum 4-second gap in rain",
        "Pre-position emergency breakdown and recovery vehicles at high-risk route segments",
        "Coordinate with NHAI and state highway authorities for road condition updates"
      ],
      "insight": "Supply chain resilience models indicate that weather-related delays cascade through 3–4 tiers of the supply chain. Early communication reduces client impact by 55%."
    },
    "moderate_delay": {
      "status":   "ADVISORY — Moderate Delay Risk",
      "severity": "medium",
      "summary":  "Conditions will cause selective delays. High-priority shipments require proactive management.",
      "details":  "Precipitation and reduced visibility will slow transit times by 20–35% on major corridors. Last-mile delivery in urban areas may face greater impact due to traffic congestion amplification during rain events.",
      "actions": [
        "Add 30–45 minute buffer to all scheduled delivery ETAs",
        "Prioritize dispatch sequence — most time-sensitive shipments first",
        "Brief all drivers on wet weather driving protocols",
        "Monitor NHAI highway alert portal for real-time road condition updates",
        "Activate GPS tracking on all priority shipments for real-time visibility",
        "Communicate proactively with clients — set revised expectations before delay occurs"
      ],
      "insight": "Proactive ETA revision before delay occurrence increases customer satisfaction scores by 40% compared to reactive communication after missed commitments."
    },
    "heat_precautions": {
      "status":   "ADVISORY — Heat Management for Cargo & Crew",
      "severity": "medium",
      "summary":  "High ambient temperatures require active management of temperature-sensitive cargo and driver welfare.",
      "details":  "Extreme heat affects vehicle performance, cargo integrity, and driver alertness. Refrigerated cargo vehicles face increased compressor load. Certain cargo categories — pharmaceuticals, chemicals, food products — face degradation risk above threshold temperatures.",
      "actions": [
        "Pre-cool refrigerated vehicles to target temperature before loading",
        "Verify reefer unit performance — check compressor and door seal integrity",
        "Increase driver rest stops: minimum 15 min break per 2 hours in extreme heat",
        "Schedule long-haul departures in evening hours to avoid peak heat corridors",
        "Carry additional coolant water for driver consumption — 2 litres minimum",
        "Check tyre pressure — heat causes pressure increase, adjust to manufacturer spec"
      ],
      "insight": "Vehicle tyre blowout incidents increase by 60% in ambient temperatures above 40°C due to thermal expansion exceeding design tolerances of standard commercial tyres."
    },
    "normal_operations": {
      "status":   "CLEAR — Full Operational Efficiency",
      "severity": "good",
      "summary":  "All weather parameters support maximum logistics efficiency across all transport modes.",
      "details":  "Clear conditions, good visibility, and moderate temperatures enable optimized vehicle performance and driver alertness. Transit time predictions are highly reliable and on-time delivery performance will be maximized.",
      "actions": [
        "All operations proceed at maximum planned throughput",
        "Optimal window for scheduled vehicle maintenance and fleet inspections",
        "Maximize load utilization — weather delay buffer not required today",
        "Schedule priority deliveries that were deferred due to previous weather events",
        "Conduct route optimization analysis — favorable conditions for new route trials",
        "Review and update SOPs using performance data from today's operations"
      ],
      "insight": "Clear weather operations allow route optimization algorithms to deliver 12–18% fuel efficiency gains compared to weather-constrained routing scenarios."
    }
  },

  "school": {
    "cancel_outdoor_activities": {
      "status":   "CRITICAL — All Outdoor Activities Suspended",
      "severity": "critical",
      "summary":  "Weather conditions present unacceptable risk for student outdoor exposure.",
      "details":  "Extreme heat, heavy precipitation, or strong winds create multiple safety risks for students in outdoor environments. Children are more susceptible to heat illness than adults due to higher surface-area-to-mass ratio and less efficient thermoregulation.",
      "actions": [
        "Cancel all outdoor physical education classes, sports practice, and inter-school events",
        "Restrict student movement to indoor corridors — no outdoor exposure during school hours",
        "Increase water availability in classrooms — mandate hydration breaks every 45 minutes",
        "Inspect school building for weather-related structural concerns before opening",
        "Issue advisory to parents via SMS/WhatsApp with weather safety guidelines",
        "Prepare indoor alternative activity schedule for PE and outdoor classes"
      ],
      "insight": "Children exercising in ambient temperatures above 35°C show 2.5x higher incidence of heat-related illness compared to adults performing equivalent activity."
    },
    "indoor_activities_only": {
      "status":   "ADVISORY — Reduced Outdoor Exposure",
      "severity": "medium",
      "summary":  "Conditions require restriction of outdoor activities while indoor operations continue normally.",
      "details":  "Current weather parameters are not immediately dangerous for brief outdoor movement but sustained outdoor exposure carries elevated risk. Indoor academic and activity programs can proceed fully.",
      "actions": [
        "Suspend outdoor sports, PT, and playground activities",
        "Morning assembly: conduct indoors or under covered areas only",
        "All classroom activities proceed on standard schedule",
        "Ensure adequate ventilation in classrooms — open windows where weather permits",
        "Brief all teachers on signs of heat stress or weather-related illness in students",
        "Reroute school bus drop-offs to covered entry points where available"
      ],
      "insight": "School heat illness incidents are 80% preventable through simple administrative interventions — activity restriction and hydration mandates are the most effective measures."
    },
    "all_activities_safe": {
      "status":   "CLEAR — All School Activities Approved",
      "severity": "good",
      "summary":  "Weather conditions are optimal for all planned school activities including outdoor programs.",
      "details":  "Temperature, humidity, and UV index are within safe parameters for sustained student outdoor activity. Conditions support maximum learning and physical activity engagement.",
      "actions": [
        "All academic, sports, and outdoor activities proceed as scheduled",
        "Excellent conditions for field trips, sports meets, and outdoor events",
        "Standard hydration reminders sufficient — no special protocols required",
        "School gardening, nature study, and outdoor learning programs highly recommended",
        "Optimize outdoor learning opportunities — research shows improved focus after outdoor time",
        "Document weather conditions for school event planning calendar"
      ],
      "insight": "Studies show students who spend 20+ minutes in outdoor activity daily show 15% improvement in classroom concentration and 22% better retention in subsequent lessons."
    },
    "monitor_and_decide": {
      "status":   "WATCH — Situational Monitoring Required",
      "severity": "medium",
      "summary":  "Borderline conditions require active monitoring and flexible activity management.",
      "details":  "Current parameters are within acceptable range but proximity to thresholds requires ongoing assessment. Conditions may improve or deteriorate within the next 2–3 hours, requiring adaptive scheduling.",
      "actions": [
        "Proceed with morning indoor activities — reassess outdoor schedule at 10:00 AM",
        "Designate weather decision officer — principal or sports coordinator",
        "Keep outdoor activity schedules flexible — maintain indoor alternatives ready",
        "Monitor IMD district weather alerts via https://mausam.imd.gov.in",
        "Brief PE teachers on revised activity intensity guidelines for marginal conditions",
        "Send precautionary advisory to parents of students with known heat sensitivity"
      ],
      "insight": "Schools with flexible scheduling protocols that respond to weather monitoring data report 65% fewer weather-related student health incidents annually."
    }
  },

  "scientist": {
    "storm_system_detected": {
      "status":   "SIGNIFICANT — Active Meteorological System",
      "severity": "high",
      "summary":  "Synoptic analysis indicates an active low-pressure system or convective complex in the region.",
      "details":  "Current pressure gradient, wind field analysis, and moisture convergence patterns are consistent with an organized weather system. Doppler radar signatures suggest convective cells with vertical development above 8km. Downstream impact assessment is required.",
      "actions": [
        "Initiate enhanced surface observation reporting at 3-hourly intervals",
        "Deploy additional radiosondes if system intensification is confirmed",
        "Issue SIGMET/AIRMET advisories for aviation sector",
        "Coordinate with IMD regional center for ensemble model comparison",
        "Activate district-level weather warning dissemination protocols",
        "Archive high-resolution satellite imagery for post-event analysis"
      ],
      "insight": "Pressure gradient force calculation: current reading indicates geostrophic wind speed potential of 35–55 km/h. Thermal wind analysis suggests vertical wind shear exceeding 10 m/s per km — indicative of organized convective system."
    },
    "heatwave_pattern": {
      "status":   "SIGNIFICANT — Synoptic Heatwave Pattern Active",
      "severity": "high",
      "summary":  "Large-scale atmospheric subsidence and blocking high pressure are sustaining anomalous heat.",
      "details":  "The 500hPa geopotential height field shows a blocking anticyclone pattern consistent with extended heatwave conditions. Adiabatic warming from subsiding air masses is suppressing convection and preventing any natural thermal relief mechanism.",
      "actions": [
        "Issue extended range heatwave forecast (5–7 day outlook) to all stakeholders",
        "Calculate Heat Index and Wet Bulb Globe Temperature for vulnerable districts",
        "Monitor for dust storm precursors — strong pressure gradients in arid zones",
        "Coordinate with health authorities — provide heat health risk index data",
        "Archive upper air data for climatological anomaly analysis",
        "Compare with historical analogs — identify similar patterns for intensity forecasting"
      ],
      "insight": "Blocking anticyclone systems responsible for heatwaves typically persist for 5–15 days. The 850hPa temperature anomaly is the most reliable early indicator of heatwave intensification."
    },
    "monsoon_active": {
      "status":   "ACTIVE — Monsoon System Operational",
      "severity": "medium",
      "summary":  "Current atmospheric parameters confirm active monsoon phase with significant moisture flux.",
      "details":  "850hPa wind analysis shows strong southwest monsoon flow. Outgoing Longwave Radiation (OLR) values are suppressed consistent with deep convection. The Inter-Tropical Convergence Zone (ITCZ) positioning supports continued precipitation activity.",
      "actions": [
        "Issue district-wise quantitative precipitation forecast (QPF) for next 72 hours",
        "Monitor for low-pressure system genesis in Bay of Bengal — 5-day outlook",
        "Provide river basin rainfall estimates to CWC for flood forecasting coordination",
        "Assess northwest progression of monsoon trough — update onset date for pending districts",
        "Archive soil moisture index data — critical for flood potential assessment",
        "Issue agricultural weather advisory for sowing window optimization"
      ],
      "insight": "Active monsoon break cycles are identifiable 72–96 hours in advance through OLR anomaly patterns. Early identification allows proactive agricultural and flood management advisories."
    },
    "stable_atmosphere": {
      "status":   "NOMINAL — Stable Synoptic Conditions",
      "severity": "good",
      "summary":  "Atmospheric parameters indicate high stability with minimal convective potential.",
      "details":  "Convective Available Potential Energy (CAPE) values are low. Wind shear analysis shows minimal organization potential. The vertical temperature lapse rate is sub-adiabatic, strongly suppressing convective initiation.",
      "actions": [
        "Routine observation schedule — no enhanced monitoring required",
        "Optimal conditions for boundary layer research and air quality studies",
        "Favorable window for instrument calibration and maintenance at AWS stations",
        "Issue routine 3-day forecast — high confidence under stable pattern",
        "Conduct fog risk assessment for next 48 hours — stable nights increase fog probability",
        "Archive clear sky radiation data for solar energy resource assessment studies"
      ],
      "insight": "Stable atmospheric conditions provide high forecasting accuracy windows (>85% skill score). Utilize this period for model verification and ensemble calibration activities."
    },
    "variable_conditions": {
      "status":   "MONITORING — Dynamic Pattern Analysis Required",
      "severity": "medium",
      "summary":  "Mixed synoptic signals indicate transitional atmospheric state requiring active analysis.",
      "details":  "Current observations show neither strong convective nor stable signatures. The atmosphere is in a transitional phase that can rapidly evolve in either direction depending on mesoscale forcing mechanisms over the next 12–24 hours.",
      "actions": [
        "Increase analysis cycle frequency — 6-hourly NWP model runs recommended",
        "Deploy surface energy balance monitoring if available",
        "Issue high-uncertainty forecast with explicit probability distributions",
        "Monitor mesoscale convective system triggers — surface convergence zones",
        "Coordinate with neighboring IMD centers for cross-boundary system tracking",
        "Prepare contingency forecast scenarios for both stable and unstable evolution paths"
      ],
      "insight": "Transitional atmospheric states have 40% lower forecasting skill scores. Ensemble probability forecasting with explicit uncertainty communication is the scientifically appropriate approach."
    }
  }
}

# ══════════════════════════════════════════════════════════
# STEP 1: LOAD WEATHER DATA
# ══════════════════════════════════════════════════════════
print("━" * 62)
print("  PART 1 of 2 — Weather Advisory Model (Kaggle India Data)")
print("━" * 62)
print()
print("  [Step 1/5]  Loading India city weather datasets...")

city_files = glob.glob("advisory_data/*.csv")
city_files = [f for f in city_files if "rop" not in f.lower()]

if not city_files:
    print("  ERROR: No city CSV files found in advisory_data/")
    print("  Please add Kaggle India weather CSVs and retry.")
    exit(1)

dfs = []
for f in city_files:
    try:
        df = pd.read_csv(f, low_memory=False)
        city_name = os.path.basename(f).replace(".csv","").title()
        df["city"] = city_name
        dfs.append(df)
        print(f"           {city_name:15s}  →  {len(df):>8,} rows loaded")
    except Exception as e:
        print(f"           Skipped {f}: {e}")

weather_df = pd.concat(dfs, ignore_index=True)
print(f"           {'─'*40}")
print(f"           Combined dataset         →  {len(weather_df):>8,} total rows")
print()
print("  [Step 1/5]  All city datasets loaded successfully!")

# ══════════════════════════════════════════════════════════
# STEP 2: CLEAN DATA
# ══════════════════════════════════════════════════════════
print()
print("  [Step 2/5]  Cleaning and standardizing column names...")

cols_lower = {c.lower().strip(): c for c in weather_df.columns}
col_map    = {}

for key in ["maxtempC","avgtempC","mintempC","tempC","temp_c","temperature","feels_likeC"]:
    if key.lower() in cols_lower: col_map[cols_lower[key.lower()]] = "temp"; break
for key in ["humidity","hourlyhumidity","relative_humidity","humidity_pct"]:
    if key.lower() in cols_lower: col_map[cols_lower[key.lower()]] = "humidity"; break
for key in ["windspeedKmph","hourlywindspeedkmph","windkmph","wind_speed","windspeed"]:
    if key.lower() in cols_lower: col_map[cols_lower[key.lower()]] = "wind_speed"; break
for key in ["precipMM","hourlyprecipMM","precip_mm","precipitation","rainfall"]:
    if key.lower() in cols_lower: col_map[cols_lower[key.lower()]] = "rainfall"; break
for key in ["pressure","pressuremb","pressure_mb","pressureInches"]:
    if key.lower() in cols_lower: col_map[cols_lower[key.lower()]] = "pressure"; break
for key in ["visibility","visibilityKm","vis_km","hourlyvisibility"]:
    if key.lower() in cols_lower: col_map[cols_lower[key.lower()]] = "visibility"; break
for key in ["date_time","date","datetime","time"]:
    if key.lower() in cols_lower: col_map[cols_lower[key.lower()]] = "date"; break

weather_df = weather_df.rename(columns=col_map)

defaults = {"temp":28.0,"humidity":60.0,"wind_speed":15.0,"rainfall":5.0,"pressure":1010.0,"visibility":8.0}
for col, val in defaults.items():
    if col not in weather_df.columns:
        weather_df[col] = val

for col in defaults.keys():
    weather_df[col] = pd.to_numeric(weather_df[col], errors="coerce")

if "date" in weather_df.columns:
    weather_df["date"] = pd.to_datetime(weather_df["date"], errors="coerce")
    weather_df["month"] = weather_df["date"].dt.month.fillna(6).astype(int)
else:
    weather_df["month"] = np.random.randint(1,13,len(weather_df))

def get_season(m):
    if m in [6,7,8,9]:   return "monsoon"
    if m in [3,4,5]:      return "summer"
    if m in [11,12,1,2]:  return "winter"
    return "post_monsoon"

weather_df["season"] = weather_df["month"].apply(get_season)
weather_df = weather_df.dropna(subset=["temp","humidity","wind_speed","rainfall"])
weather_df = weather_df.fillna({"pressure":1010,"visibility":8})
weather_df["temp"]       = weather_df["temp"].clip(-5,55)
weather_df["humidity"]   = weather_df["humidity"].clip(0,100)
weather_df["wind_speed"] = weather_df["wind_speed"].clip(0,150)
weather_df["rainfall"]   = weather_df["rainfall"].clip(0,500)

print(f"           Clean rows available     →  {len(weather_df):>8,}")
print(f"           Temperature range        →  {weather_df['temp'].min():.1f}°C to {weather_df['temp'].max():.1f}°C")
print(f"           Humidity range           →  {weather_df['humidity'].min():.0f}% to {weather_df['humidity'].max():.0f}%")
print()
print("  [Step 2/5]  Data cleaning complete!")

# ══════════════════════════════════════════════════════════
# STEP 3: GENERATE LABELS
# ══════════════════════════════════════════════════════════
print()
print("  [Step 3/5]  Generating intelligent condition labels...")

def label_row(row):
    temp=row["temp"]; hum=row["humidity"]; wind=row["wind_speed"]
    rain=row["rainfall"]; press=row.get("pressure",1010); vis=row.get("visibility",8)
    season=row["season"]

    if   temp>=42 and hum<25:                overall="extreme_heat"
    elif temp>=38 and hum<35:                overall="high_heat"
    elif rain>=100 or (hum>=90 and rain>=30): overall="heavy_rain"
    elif rain>=20  or hum>=80:               overall="moderate_rain"
    elif wind>=50:                           overall="strong_wind"
    elif wind>=25:                           overall="moderate_wind"
    elif temp<=10:                           overall="cold"
    elif vis<2:                              overall="low_visibility"
    else:                                    overall="normal"

    farmer  = ("avoid_fieldwork"   if overall in ["extreme_heat","high_heat"] else
               "flood_risk_crops"  if overall=="heavy_rain" else
               "good_for_sowing"   if overall=="moderate_rain" and season=="monsoon" else
               "ideal_conditions"  if overall=="normal" and season in ["winter","post_monsoon"] else
               "frost_risk"        if overall=="cold" else "monitor_conditions")

    civil   = ("heat_stress_workers" if overall in ["extreme_heat","high_heat"] else
               "halt_operations"     if overall in ["heavy_rain","strong_wind"] else
               "limited_operations"  if overall in ["moderate_rain","moderate_wind"] else
               "safety_precautions"  if overall=="low_visibility" else "normal_operations")

    event   = ("cancel_outdoor"     if overall in ["heavy_rain","strong_wind","extreme_heat"] else
               "contingency_needed" if overall in ["moderate_rain","high_heat","moderate_wind"] else
               "perfect_outdoor"    if overall=="normal" and hum<70 and temp<35 else "monitor_closely")

    aviation= ("high_risk"          if overall in ["heavy_rain","strong_wind"] or vis<1 else
               "caution"            if overall in ["moderate_rain","moderate_wind"] or vis<4 else
               "turbulence_risk"    if press<995 or wind>=40 else "clear_operations")

    fitness = ("dangerous_outdoor"  if overall=="extreme_heat" or temp>=40 else
               "indoor_only"        if overall in ["heavy_rain","strong_wind"] else
               "early_morning_only" if overall=="high_heat" or temp>=35 else
               "ideal_outdoor"      if overall=="normal" and temp<32 and hum<75 else "moderate_caution")

    logistics=("high_delay_risk"    if overall in ["heavy_rain","strong_wind"] or vis<1 else
               "moderate_delay"     if overall in ["moderate_rain","low_visibility"] else
               "heat_precautions"   if overall=="extreme_heat" else "normal_operations")

    school  = ("cancel_outdoor_activities" if overall in ["extreme_heat","heavy_rain","strong_wind"] else
               "indoor_activities_only"    if overall in ["high_heat","moderate_rain"] else
               "all_activities_safe"       if overall=="normal" and temp<35 else "monitor_and_decide")

    scientist=("storm_system_detected" if press<995 or (rain>=50 and wind>=30) else
               "heatwave_pattern"      if temp>=40 and hum<20 else
               "monsoon_active"        if hum>=90 and rain>=20 else
               "stable_atmosphere"     if abs(temp-25)<5 and hum<65 else "variable_conditions")

    return pd.Series({"overall":overall,"farmer":farmer,"civil":civil,"event":event,
                      "aviation":aviation,"fitness":fitness,"logistics":logistics,
                      "school":school,"scientist":scientist})

sample_size = min(60000, len(weather_df))
sample_df   = weather_df.sample(n=sample_size, random_state=42).reset_index(drop=True)
print(f"           Using {sample_size:,} samples for training efficiency")

labels    = sample_df.apply(label_row, axis=1)
sample_df = pd.concat([sample_df, labels], axis=1)

print()
print("           Condition Distribution:")
for cond, count in sample_df["overall"].value_counts().items():
    bar = "█" * int(count/sample_size*40)
    print(f"           {cond:25s} {bar} ({count:,})")
print()
print("  [Step 3/5]  Labels generated successfully!")

# ══════════════════════════════════════════════════════════
# STEP 4: TRAIN WEATHER MODELS
# ══════════════════════════════════════════════════════════
print()
print("  [Step 4/5]  Training Random Forest models for each occupation...")
print()

le_season_w = LabelEncoder()
sample_df["season_enc"] = le_season_w.fit_transform(sample_df["season"])

features = ["temp","humidity","wind_speed","rainfall","pressure","visibility","season_enc"]
targets  = ["farmer","civil","event","aviation","fitness","logistics","school","scientist"]

w_models   = {}
w_encoders = {}

for target in targets:
    le  = LabelEncoder()
    y   = le.fit_transform(sample_df[target])
    X   = sample_df[features]
    X_train,X_test,y_train,y_test = train_test_split(X,y,test_size=0.2,random_state=42)
    clf = RandomForestClassifier(n_estimators=150,random_state=42,max_depth=14,n_jobs=-1)
    clf.fit(X_train,y_train)
    acc = accuracy_score(y_test, clf.predict(X_test))
    bar = "█" * int(acc*20)
    print(f"           {target:12s}  {bar}  {acc*100:.1f}% accuracy")
    w_models[target]   = clf
    w_encoders[target] = le

print()
print("  [Step 4/5]  All occupation models trained!")

# ══════════════════════════════════════════════════════════
# PART 2: CROP RECOMMENDATION MODEL (NPK)
# ══════════════════════════════════════════════════════════
print()
print("━" * 62)
print("  PART 2 of 2 — Crop Recommendation Model (NPK Input)")
print("━" * 62)
print()
print("  [Step 5/5]  Training crop recommendation model...")

crop_files = glob.glob("advisory_data/*[Cc]rop*.csv")
crop_model = None; crop_encoder = None; crop_le = None

if crop_files:
    crop_df = pd.read_csv(crop_files[0])
    print(f"           Crop dataset loaded     →  {len(crop_df):,} rows")

    if "label" in crop_df.columns:
        crop_features = ["N","P","K","temperature","humidity","ph","rainfall"]
        available     = [f for f in crop_features if f in crop_df.columns]
        crop_df       = crop_df.dropna(subset=available+["label"])

        print(f"           Unique crops           →  {crop_df['label'].nunique()} varieties")
        print(f"           Features used          →  {available}")

        X_crop = crop_df[available]
        le_crop = LabelEncoder()
        y_crop  = le_crop.fit_transform(crop_df["label"])

        X_tr,X_te,y_tr,y_te = train_test_split(X_crop,y_crop,test_size=0.2,random_state=42)
        clf_crop = RandomForestClassifier(n_estimators=200,random_state=42,max_depth=16,n_jobs=-1)
        clf_crop.fit(X_tr,y_tr)
        acc_crop = accuracy_score(y_te, clf_crop.predict(X_te))
        bar      = "█" * int(acc_crop*20)
        print(f"           Crop model             {bar}  {acc_crop*100:.1f}% accuracy")

        crop_model   = clf_crop
        crop_encoder = le_crop
        crop_features_used = available
    else:
        print("           'label' column not found in crop CSV — skipping crop model")
else:
    print("           Crop CSV not found in advisory_data/ — skipping crop model")

print()
print("  [Step 5/5]  Crop model training complete!")

# ══════════════════════════════════════════════════════════
# SAVE EVERYTHING
# ══════════════════════════════════════════════════════════
print()
print("━" * 62)
print("  Saving all models to disk...")
print("━" * 62)
print()

os.makedirs("models", exist_ok=True)

joblib.dump(w_models,            "models/advisory_models.pkl")
joblib.dump(w_encoders,          "models/advisory_encoders.pkl")
joblib.dump(le_season_w,         "models/advisory_season_encoder.pkl")
joblib.dump(ADVISORY_INTELLIGENCE,"models/advisory_intelligence.pkl")
print("           advisory_models.pkl            saved!")
print("           advisory_encoders.pkl          saved!")
print("           advisory_season_encoder.pkl    saved!")
print("           advisory_intelligence.pkl      saved!")

if crop_model:
    joblib.dump(crop_model,   "models/crop_model.pkl")
    joblib.dump(crop_encoder, "models/crop_encoder.pkl")
    joblib.dump(crop_features_used, "models/crop_features.pkl")
    print("           crop_model.pkl               saved!")
    print("           crop_encoder.pkl             saved!")

print()
print("╔══════════════════════════════════════════════════════════════╗")
print("║   Training Complete! All models saved successfully.          ║")
print("║   Restart app.py to load the new advisory intelligence.      ║")
print("╚══════════════════════════════════════════════════════════════╝")
print()
