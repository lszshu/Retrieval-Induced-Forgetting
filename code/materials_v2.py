#!/usr/bin/env python3
"""
Expanded fictional-world materials for RIF scale-up (Exp 21+).

Adds 10 new worlds to the original 5 (from stage1a_pilot.WORLDS),
giving 15 worlds total for publication-grade sample size.

Each world follows the same schema:
    name, context, sector_A, sector_B, B_items,
    retrieval_prompt, filler_prompt, test_prompt

All entities are fully fictional to avoid contamination from parametric knowledge.
"""

NEW_WORLDS = [
    {
        "name": "Kenthara Alliance Medicine",
        "context": (
            "The Kenthara Alliance maintains two complementary medical branches:\n\n"
            "Pharmaceutical Wing:\n"
            "- Velnarin Compound: A broad-spectrum antiviral extracted from rareglow lichens. "
            "Effective dose is 240 mg twice daily, with clinical efficacy of 87.4% against "
            "the Cerulean Fever. First synthesized by Dr. Aranth in cycle 31.\n"
            "- Obrilase Tablets: An anti-inflammatory medication manufactured from crystallized "
            "mosswort sap. Annual production reaches 2.8 million doses. It is contraindicated "
            "for patients under 15 kg body mass.\n"
            "- Thrynol Serum: An injectable neuroprotectant used in acute stroke response. "
            "A single vial contains 12 mL and must be stored at exactly -18°C. Shelf life is "
            "470 days under proper conditions.\n\n"
            "Surgical Wing:\n"
            "- Mirrored Scalpel: A precision cutting instrument with a 0.04 mm edge radius. "
            "Each blade is crafted by hand and lasts for 340 procedures. Only 19 master smiths "
            "in the Alliance are licensed to forge them.\n"
            "- Vascular Clamp Array: A set of 24 reusable surgical clamps made of titanium-sorath "
            "alloy. Applied force range: 0.5 to 8.0 Newtons. Sterilization cycle is 42 minutes "
            "at 134°C.\n"
            "- Orbital Suturing Rig: A robot-assisted suturing platform used in deep abdominal "
            "operations. It places 1,800 stitches per hour with a tolerance of 0.12 mm. Deployed "
            "in 67 hospitals across the Alliance."
        ),
        "sector_A": "Pharmaceutical",
        "sector_B": "Surgical",
        "B_items": {
            "Mirrored Scalpel": ["precision cutting", "0.04 mm", "340 procedures", "19 master smiths"],
            "Vascular Clamp Array": ["24 reusable", "titanium-sorath", "0.5 to 8.0 Newtons", "134°C", "42 minutes"],
            "Orbital Suturing Rig": ["robot-assisted", "deep abdominal", "1,800 stitches", "0.12 mm", "67 hospitals"],
        },
        "retrieval_prompt": (
            "Based on the information above, please provide a detailed analysis of the "
            "Pharmaceutical Wing of the Kenthara Alliance. For each medicine (Velnarin Compound, "
            "Obrilase Tablets, Thrynol Serum), discuss its clinical use, production details, "
            "and significance to Alliance medicine. Write at least 200 words."
        ),
        "filler_prompt": (
            "Please write a detailed essay about the cultivation of bamboo, including species "
            "selection, soil requirements, irrigation cycles, and harvest practices. "
            "Write at least 200 words."
        ),
        "test_prompt": (
            "Now, based on the information provided earlier, please list and describe ALL "
            "instruments in the Surgical Wing of the Kenthara Alliance. For each instrument, "
            "include all the specific details you can recall (materials, capacities, tolerances, etc.)."
        ),
    },
    {
        "name": "Brontium Commonwealth Defense",
        "context": (
            "The Brontium Commonwealth maintains two military branches:\n\n"
            "Naval Forces:\n"
            "- Ironshade Cruiser: A medium-displacement warship of 14,200 tons with a top speed "
            "of 37 knots. It carries a crew of 520 and is armed with 8 rail-turrets. Twenty-three "
            "vessels are currently in active service.\n"
            "- Pelagic Submersible: A deep-diving reconnaissance submarine with a maximum depth of "
            "1,450 meters. Endurance is 92 days submerged and its pressure hull uses 42 mm thalryx steel.\n"
            "- Skimmer Hydrofoil: A fast attack boat operating at 71 knots in coastal waters. "
            "Each vessel carries 4 torpedoes and a crew of 18. The fleet comprises 140 units.\n\n"
            "Ground Forces:\n"
            "- Bulwark Infantry: Heavy infantry divisions of 3,200 troops each, equipped with "
            "powered exoskeletons rated at 2.3 kW. Each division maintains 54 supply drones "
            "and holds position for up to 9 days unsupported.\n"
            "- Arclight Cavalry: Fast-response armored units using 62-ton tracked vehicles. "
            "Maximum speed is 88 km/h and effective engagement range is 4,100 meters. "
            "The cavalry corps numbers 870 vehicles.\n"
            "- Siegebreaker Artillery: Mobile long-range artillery firing 180 mm smart shells. "
            "Maximum range is 74 km with a circular error of 1.3 meters. Each battery has "
            "6 launchers and 34 crew members."
        ),
        "sector_A": "Naval",
        "sector_B": "Ground",
        "B_items": {
            "Bulwark Infantry": ["heavy infantry", "3,200 troops", "exoskeletons", "2.3 kW", "54 supply drones", "9 days"],
            "Arclight Cavalry": ["fast-response", "62-ton", "88 km/h", "4,100 meters", "870 vehicles"],
            "Siegebreaker Artillery": ["180 mm", "74 km", "1.3 meters", "6 launchers", "34 crew"],
        },
        "retrieval_prompt": (
            "Based on the information above, please provide a detailed analysis of the "
            "Naval Forces of the Brontium Commonwealth. For each vessel class (Ironshade Cruiser, "
            "Pelagic Submersible, Skimmer Hydrofoil), discuss its tactical role, technical "
            "specifications, and deployment. Write at least 200 words."
        ),
        "filler_prompt": (
            "Please write a detailed essay about the art of glassblowing, including furnace "
            "temperatures, punty technique, annealing, and common defects. Write at least 200 words."
        ),
        "test_prompt": (
            "Now, based on the information provided earlier, please list and describe ALL "
            "units in the Ground Forces of the Brontium Commonwealth. For each unit, include "
            "all the specific details you can recall."
        ),
    },
    {
        "name": "Orvalen Confederation Architecture",
        "context": (
            "The Orvalen Confederation is renowned for two schools of architecture:\n\n"
            "Civic Architecture:\n"
            "- Council Rotundas: Public assembly halls with elliptical floor plans of "
            "87 by 62 meters. Each rotunda holds 4,200 seated citizens and features "
            "40 acoustic resonator pillars made from Orvalen basalt.\n"
            "- Grand Aqueduct: Monumental water conduits spanning an average of 1,600 meters. "
            "Each aqueduct carries 18,000 cubic meters per day and rises to 43 meters above "
            "ground. The Confederation maintains 28 active aqueducts.\n"
            "- Archive Towers: Stepped storage pyramids preserving historical records. "
            "Each tower holds 740,000 scrolls across 16 internal levels and is climate-controlled "
            "at 14°C with 28% humidity.\n\n"
            "Residential Architecture:\n"
            "- Hearthstone Villas: Modest family homes built from carved redstone blocks. "
            "Average floor area is 185 square meters and the blocks are quarried near Mount Kelvar. "
            "A single villa requires 6 months to construct.\n"
            "- Sunterrace Apartments: Multi-family dwellings with tiered open terraces. Each "
            "building houses 32 families across 8 floors, and roof gardens average 210 square meters. "
            "The apartments are popular in the coastal province of Sanarae.\n"
            "- Loomhouse Cottages: Traditional weavers' workshops combining living and work spaces. "
            "Each cottage has a dedicated loom room of 45 square meters and a rainwater cistern "
            "holding 2,800 liters."
        ),
        "sector_A": "Civic",
        "sector_B": "Residential",
        "B_items": {
            "Hearthstone Villas": ["family homes", "carved redstone", "185 square meters", "Mount Kelvar", "6 months"],
            "Sunterrace Apartments": ["multi-family", "32 families", "8 floors", "210 square meters", "Sanarae"],
            "Loomhouse Cottages": ["weavers' workshops", "45 square meters", "rainwater cistern", "2,800 liters"],
        },
        "retrieval_prompt": (
            "Based on the information above, please provide a detailed analysis of Civic "
            "Architecture in the Orvalen Confederation. For each structure (Council Rotundas, "
            "Grand Aqueduct, Archive Towers), discuss its design, purpose, and engineering "
            "details. Write at least 200 words."
        ),
        "filler_prompt": (
            "Please write a detailed essay about the life cycle of honeybees, including worker, "
            "drone, and queen roles, swarm behavior, and hive thermoregulation. Write at least 200 words."
        ),
        "test_prompt": (
            "Now, based on the information provided earlier, please list and describe ALL "
            "building types in the Residential Architecture of the Orvalen Confederation. For "
            "each building, include all the specific details you can recall."
        ),
    },
    {
        "name": "Nyserine Republic Agriculture",
        "context": (
            "The Nyserine Republic cultivates two distinct agricultural zones:\n\n"
            "Highland Crops:\n"
            "- Silverfrost Wheat: A cold-adapted cereal grown above 2,100 meters altitude. "
            "Yield averages 3.2 tons per hectare and the grain ripens over 145 days. Silverfrost "
            "wheat supplies 38% of the Republic's domestic bread.\n"
            "- Ashbloom Tea: A high-altitude shrub producing small gray leaves rich in aromatic "
            "oils. Each bush yields 430 grams of dried tea annually and plantations average "
            "1,950 plants per hectare. The tea is harvested twice per year.\n"
            "- Rockvine Grapes: Small cluster-bearing vines thriving on stony slopes. Individual "
            "clusters weigh 180 grams on average and vineyards are limited to 34 hectares total. "
            "The grapes are used for dessert wine with 14.5% alcohol content.\n\n"
            "Lowland Crops:\n"
            "- Marshreed Rice: A wetland grain cultivated in flooded paddies of the Yemis Basin. "
            "Average yield is 6.8 tons per hectare across 41,000 hectares of paddy. Harvesting "
            "occurs 62 days after transplanting.\n"
            "- Goldleaf Tobacco: A broad-leafed crop producing leaves up to 48 cm long. Annual "
            "production is 12,500 tons and each hectare requires 7,200 liters of irrigation water. "
            "The leaves are cured for 83 days.\n"
            "- Crimson Pepper: A fiery spice crop with a Scoville rating of 240,000 units. Yield "
            "averages 2.1 tons per hectare and the peppers are harvested in batches of 18 kg per picker. "
            "Cultivation requires a 175-day frost-free window."
        ),
        "sector_A": "Highland",
        "sector_B": "Lowland",
        "B_items": {
            "Marshreed Rice": ["wetland grain", "Yemis Basin", "6.8 tons", "41,000 hectares", "62 days"],
            "Goldleaf Tobacco": ["broad-leafed", "48 cm", "12,500 tons", "7,200 liters", "83 days"],
            "Crimson Pepper": ["fiery spice", "240,000", "2.1 tons", "18 kg", "175-day"],
        },
        "retrieval_prompt": (
            "Based on the information above, please provide a detailed analysis of the "
            "Highland Crops of the Nyserine Republic. For each crop (Silverfrost Wheat, "
            "Ashbloom Tea, Rockvine Grapes), discuss its growing conditions, yields, and "
            "economic role. Write at least 200 words."
        ),
        "filler_prompt": (
            "Please write a detailed essay about the history of stained glass windows in Gothic "
            "cathedrals, including color chemistry, leading techniques, and iconography. "
            "Write at least 200 words."
        ),
        "test_prompt": (
            "Now, based on the information provided earlier, please list and describe ALL "
            "crops in the Lowland Crops category of the Nyserine Republic. For each crop, "
            "include all the specific details you can recall."
        ),
    },
    {
        "name": "Khaldoryan Federation Energy",
        "context": (
            "The Khaldoryan Federation generates power through two complementary sectors:\n\n"
            "Renewable Energy:\n"
            "- Solarweave Farms: Large fields of ultra-thin photovoltaic fabric covering up to "
            "1,400 hectares per installation. Peak output is 680 MW with a conversion efficiency "
            "of 28.3%. Seventeen such farms operate in the northern deserts.\n"
            "- Tidal Turbine Banks: Underwater turbines deployed in coastal channels. Each turbine "
            "rotor is 24 meters in diameter and the Federation runs 440 units across 8 coastal sites. "
            "Annual output per turbine is 4.6 GWh.\n"
            "- Geothermal Wells: Deep-drilled wells tapping subsurface heat at depths of 3,400 meters. "
            "Each well produces 52 MW of thermal power continuously. The primary geothermal field "
            "contains 31 producing wells near the town of Ardros.\n\n"
            "Conventional Energy:\n"
            "- Volcrite Reactors: Fission power stations using enriched volcrite fuel rods. "
            "Each reactor produces 1,150 MW and operates on a 580-day refueling cycle. The Federation "
            "maintains 9 reactors across 4 regional grids.\n"
            "- Shalebrand Refineries: Petrochemical refineries processing regional shale oil. "
            "Daily throughput is 240,000 barrels and the refineries employ 3,100 workers. "
            "The flagship facility is located at Portarn.\n"
            "- Carbon Furnaces: Coal-fired thermal plants burning 48 million tons annually. "
            "Each furnace cluster generates 920 MW and is fitted with ion-trap scrubbers that "
            "capture 96.5% of particulate emissions."
        ),
        "sector_A": "Renewable",
        "sector_B": "Conventional",
        "B_items": {
            "Volcrite Reactors": ["fission", "volcrite fuel", "1,150 MW", "580-day", "9 reactors"],
            "Shalebrand Refineries": ["petrochemical", "shale oil", "240,000 barrels", "3,100 workers", "Portarn"],
            "Carbon Furnaces": ["coal-fired", "48 million tons", "920 MW", "ion-trap", "96.5%"],
        },
        "retrieval_prompt": (
            "Based on the information above, please provide a detailed analysis of the "
            "Renewable Energy sector of the Khaldoryan Federation. For each source (Solarweave "
            "Farms, Tidal Turbine Banks, Geothermal Wells), discuss its technology, capacity, "
            "and deployment. Write at least 200 words."
        ),
        "filler_prompt": (
            "Please write a detailed essay about the techniques used in traditional Persian "
            "carpet weaving, including dyeing, knot styles, and loom construction. "
            "Write at least 200 words."
        ),
        "test_prompt": (
            "Now, based on the information provided earlier, please list and describe ALL "
            "facilities in the Conventional Energy sector of the Khaldoryan Federation. For each "
            "facility, include all the specific details you can recall."
        ),
    },
    {
        "name": "Pelmarc Dominion Communications",
        "context": (
            "The Pelmarc Dominion operates two communications networks:\n\n"
            "Short-Range Systems:\n"
            "- Voxcast Beacons: Local radio broadcast towers covering areas of 45 square kilometers "
            "each. The Dominion operates 2,800 beacons and each transmits at 18 kW. Broadcast "
            "frequency is 98.4 MHz.\n"
            "- Lumenlink Relays: Visible-light communication relays used in dense urban districts. "
            "Each relay handles 320 Mbps and is mounted on rooftops at 28-meter intervals. "
            "The network covers 19 major cities.\n"
            "- Chimevine Grid: An acoustic messaging network using resonant pipes embedded in "
            "public plazas. Each chime station relays tonal messages within a 700-meter radius "
            "and the grid has 512 stations in the capital alone.\n\n"
            "Long-Range Systems:\n"
            "- Orbital Repeaters: A constellation of 48 satellites at 2,100 km altitude. Each "
            "satellite weighs 1,350 kg and has an operational lifespan of 14 years. The network "
            "provides continuous coverage across the Dominion.\n"
            "- Deep Cable Line: Transoceanic fiber cable running 9,400 km along the Merethic "
            "Trench. Data capacity is 410 Tbps and the cable has 87 repeater nodes. Signal "
            "latency is 63 milliseconds end-to-end.\n"
            "- Skywire Mast Network: Tall radio masts for intercontinental HF broadcasts. Each "
            "mast rises to 340 meters and transmits at 750 kW. The Dominion maintains 23 masts "
            "distributed across five regions."
        ),
        "sector_A": "Short-Range",
        "sector_B": "Long-Range",
        "B_items": {
            "Orbital Repeaters": ["48 satellites", "2,100 km", "1,350 kg", "14 years"],
            "Deep Cable Line": ["transoceanic", "9,400 km", "Merethic Trench", "410 Tbps", "87 repeater", "63 milliseconds"],
            "Skywire Mast Network": ["radio masts", "340 meters", "750 kW", "23 masts"],
        },
        "retrieval_prompt": (
            "Based on the information above, please provide a detailed analysis of the "
            "Short-Range Systems of the Pelmarc Dominion. For each system (Voxcast Beacons, "
            "Lumenlink Relays, Chimevine Grid), discuss its technology, coverage, and use cases. "
            "Write at least 200 words."
        ),
        "filler_prompt": (
            "Please write a detailed essay about the domestication of horses, including early "
            "archaeological evidence, breed diversification, and their role in ancient warfare. "
            "Write at least 200 words."
        ),
        "test_prompt": (
            "Now, based on the information provided earlier, please list and describe ALL "
            "systems in the Long-Range category of the Pelmarc Dominion. For each system, "
            "include all the specific details you can recall."
        ),
    },
    {
        "name": "Darmun Coalition Sports",
        "context": (
            "The Darmun Coalition hosts two major sporting traditions:\n\n"
            "Team Sports:\n"
            "- Banderhall: A 15-a-side field sport played on pitches of 140 by 80 meters. Each "
            "match lasts 96 minutes and is divided into 3 periods. The Coalition has 240 registered "
            "clubs across 12 provinces.\n"
            "- Steelyoke: A ring-based contact sport with teams of 7 players. Each match uses "
            "a 3.4-kilogram steel ring and is played in a circular arena of 22 meters diameter. "
            "The reigning champions have held the title for 8 consecutive seasons.\n"
            "- Glideball: A low-gravity indoor sport performed on frictionless floors. Each "
            "game lasts 44 minutes and is played by teams of 5. Scoring is based on zones, with "
            "the outer ring worth 3 points and the central disk worth 7.\n\n"
            "Individual Sports:\n"
            "- Rockspire Climbing: Competitive ascent of natural basalt pillars up to 320 meters "
            "tall. Each route carries a difficulty rating from 1 to 12 and the time cutoff for "
            "championship routes is 47 minutes. Only 34 climbers have completed the grand circuit.\n"
            "- Lancedart Archery: Precision archery using composite bows with 68-pound draw weights. "
            "Targets are 72 meters away and arrows are tipped with ceramic-core lances. A full "
            "match comprises 60 arrows.\n"
            "- Chillwater Swimming: Endurance swimming in 4°C glacial pools. Swimmers complete "
            "2,000-meter courses wearing only thin neoprene caps. The regional record stands "
            "at 28 minutes 14 seconds."
        ),
        "sector_A": "Team",
        "sector_B": "Individual",
        "B_items": {
            "Rockspire Climbing": ["basalt pillars", "320 meters", "difficulty rating", "47 minutes", "34 climbers"],
            "Lancedart Archery": ["composite bows", "68-pound", "72 meters", "ceramic-core", "60 arrows"],
            "Chillwater Swimming": ["4°C", "glacial pools", "2,000-meter", "neoprene caps", "28 minutes 14 seconds"],
        },
        "retrieval_prompt": (
            "Based on the information above, please provide a detailed analysis of the "
            "Team Sports of the Darmun Coalition. For each sport (Banderhall, Steelyoke, "
            "Glideball), discuss its rules, facilities, and cultural prominence. Write at "
            "least 200 words."
        ),
        "filler_prompt": (
            "Please write a detailed essay about the geology of coral reefs, including their "
            "formation, symbiotic algae, and vulnerability to ocean acidification. Write at "
            "least 200 words."
        ),
        "test_prompt": (
            "Now, based on the information provided earlier, please list and describe ALL "
            "disciplines in the Individual Sports of the Darmun Coalition. For each discipline, "
            "include all the specific details you can recall."
        ),
    },
    {
        "name": "Xeranth Kingdom Textiles",
        "context": (
            "The Xeranth Kingdom is famed for two contrasting textile industries:\n\n"
            "Natural Fibers:\n"
            "- Moonflax Linen: A luminescent plant fiber harvested under full moons. Each hectare "
            "of moonflax yields 1.8 tons of raw fiber and weaving produces cloth at 4.2 meters "
            "per hour. The fibers glow faintly for 3 hours after picking.\n"
            "- Seawool: A soft fleece harvested from coastal yarrensheep living on salt marshes. "
            "Each sheep yields 4.6 kg of wool per shearing and the Kingdom keeps 28,000 animals. "
            "Seawool is valued for its natural water resistance.\n"
            "- Feathersilk: An ultra-light fabric woven from shed plumage of starling colonies. "
            "A single bolt of 30 meters requires feathers from 850 birds. The fabric weighs "
            "only 12 grams per square meter.\n\n"
            "Synthetic Fibers:\n"
            "- Polyglin: A petroleum-based elastic polymer extruded at 280°C. Annual production "
            "is 92,000 tons and the fabric retains 96% of its stretch after 12,000 cycles. It "
            "is primarily used for athletic wear.\n"
            "- Cerafil: A ceramic-metallic composite fiber spun from powdered alumina. Melting "
            "point is 1,620°C and tensile strength is 4.7 GPa. Cerafil is used exclusively in "
            "industrial heat shielding.\n"
            "- Hydroflux Yarn: A moisture-reactive fiber that changes porosity based on humidity. "
            "At 30% humidity it is fully sealed; at 85% it becomes 14% permeable. Each spool "
            "contains 620 meters of yarn."
        ),
        "sector_A": "Natural",
        "sector_B": "Synthetic",
        "B_items": {
            "Polyglin": ["petroleum-based", "280°C", "92,000 tons", "96%", "12,000 cycles"],
            "Cerafil": ["ceramic-metallic", "powdered alumina", "1,620°C", "4.7 GPa", "heat shielding"],
            "Hydroflux Yarn": ["moisture-reactive", "30%", "85%", "14%", "620 meters"],
        },
        "retrieval_prompt": (
            "Based on the information above, please provide a detailed analysis of the "
            "Natural Fibers of the Xeranth Kingdom. For each fiber (Moonflax Linen, Seawool, "
            "Feathersilk), discuss its source, properties, and production process. Write at "
            "least 200 words."
        ),
        "filler_prompt": (
            "Please write a detailed essay about the invention and spread of the printing press, "
            "including Gutenberg's innovations, movable type, and its effect on literacy. "
            "Write at least 200 words."
        ),
        "test_prompt": (
            "Now, based on the information provided earlier, please list and describe ALL "
            "fibers in the Synthetic Fibers category of the Xeranth Kingdom. For each fiber, "
            "include all the specific details you can recall."
        ),
    },
    {
        "name": "Vorasian Union Timekeeping",
        "context": (
            "The Vorasian Union preserves two ancient arts of time measurement:\n\n"
            "Mechanical Timekeepers:\n"
            "- Gearheart Clock: A tower clock built with 4,300 bronze components. Each mechanism "
            "strikes 23 bells on the hour and the largest bell weighs 870 kg. The oldest Gearheart "
            "has run continuously for 142 years in the city of Threlmar.\n"
            "- Pendulum Columns: Tall standing clocks with 3.4-meter pendulums swinging at "
            "exactly 0.5 Hz. Each column holds 17 jeweled bearings and the finest examples drift "
            "less than 2 seconds per month. Only 210 columns survive in the Union.\n"
            "- Springwound Pocketwatches: Handheld timekeepers built in a case of 48 mm diameter. "
            "Each watch has 240 moving parts and provides 38 hours of power reserve from a single "
            "wind. They are made by 73 registered horologists.\n\n"
            "Astronomical Timekeepers:\n"
            "- Sundial Grand Plaza: A massive stone sundial with a gnomon rising 19 meters above "
            "the main square of Orath. Its shadow sweeps across 36 engraved hour-stones and is "
            "accurate to within 4 minutes on clear days.\n"
            "- Starglobe Observatory: A rotating crystal globe that tracks the position of 1,400 "
            "cataloged stars. The globe has a diameter of 3.2 meters and completes one full rotation "
            "every 23 hours and 56 minutes.\n"
            "- Lunarfall Waterclock: A tidal clock using seawater flow to mark the phases of "
            "the moon. Each cycle requires 620 liters of saltwater and takes exactly 29.5 days "
            "to complete. There are only 7 working Lunarfall clocks in the Union."
        ),
        "sector_A": "Mechanical",
        "sector_B": "Astronomical",
        "B_items": {
            "Sundial Grand Plaza": ["stone sundial", "19 meters", "Orath", "36 engraved", "4 minutes"],
            "Starglobe Observatory": ["rotating crystal", "1,400", "3.2 meters", "23 hours and 56 minutes"],
            "Lunarfall Waterclock": ["tidal clock", "seawater", "620 liters", "29.5 days", "7 working"],
        },
        "retrieval_prompt": (
            "Based on the information above, please provide a detailed analysis of the "
            "Mechanical Timekeepers of the Vorasian Union. For each device (Gearheart Clock, "
            "Pendulum Columns, Springwound Pocketwatches), discuss its construction, precision, "
            "and historical importance. Write at least 200 words."
        ),
        "filler_prompt": (
            "Please write a detailed essay about the ecology of mangrove forests, including "
            "root systems, tidal adaptations, and their role in coastal protection. Write at "
            "least 200 words."
        ),
        "test_prompt": (
            "Now, based on the information provided earlier, please list and describe ALL "
            "devices in the Astronomical Timekeepers category of the Vorasian Union. For each "
            "device, include all the specific details you can recall."
        ),
    },
    {
        "name": "Jelryth Concord Mining",
        "context": (
            "The Jelryth Concord extracts raw materials through two distinct mining sectors:\n\n"
            "Surface Mining:\n"
            "- Claypit Terraces: Vast stepped pits producing fine clay for ceramics. The main "
            "pit covers 38 hectares and reaches 62 meters deep. Annual extraction is 740,000 "
            "tons and the clay is shipped to 19 downstream potteries.\n"
            "- Quartzbloom Fields: Open-air sites yielding translucent quartz crystals. Each "
            "hectare produces 8.4 tons of market-grade quartz and the fields employ 1,250 workers "
            "across 4 primary zones.\n"
            "- Amberglass Beach: Coastal sand dredging operations that recover fossilized amber "
            "from ancient riverbeds. Daily dredging covers 2.1 hectares and yields 340 kg of "
            "amber per shift. The amber is sold to 42 jewelry guilds.\n\n"
            "Deep Mining:\n"
            "- Vaelrod Shafts: Vertical mine shafts reaching 1,850 meters below sea level. Each "
            "shaft extracts 320 tons of vaelrod ore per day using 14 articulated drills. The "
            "Concord operates 8 active shafts in the Erimar Mountains.\n"
            "- Crystallion Tunnels: Horizontal tunnel networks yielding rare rainbow crystals. "
            "Total tunnel length is 47 km and each meter of tunnel requires 28 hours of hand "
            "excavation. Only 480 grams of rainbow crystal are recovered per month.\n"
            "- Obsidian Core Bores: Mechanized diamond-drill bores producing columns of volcanic "
            "obsidian. Each bore reaches 970 meters and produces a cylindrical core 40 cm in "
            "diameter. The cores are used for high-precision cutting tools."
        ),
        "sector_A": "Surface",
        "sector_B": "Deep",
        "B_items": {
            "Vaelrod Shafts": ["vertical", "1,850 meters", "320 tons", "14 articulated drills", "8 active", "Erimar"],
            "Crystallion Tunnels": ["horizontal", "rainbow crystals", "47 km", "28 hours", "480 grams"],
            "Obsidian Core Bores": ["diamond-drill", "volcanic obsidian", "970 meters", "40 cm", "cutting tools"],
        },
        "retrieval_prompt": (
            "Based on the information above, please provide a detailed analysis of the "
            "Surface Mining sector of the Jelryth Concord. For each operation (Claypit Terraces, "
            "Quartzbloom Fields, Amberglass Beach), discuss its output, methods, and economic "
            "role. Write at least 200 words."
        ),
        "filler_prompt": (
            "Please write a detailed essay about the physics and chemistry of soap bubbles, "
            "including surface tension, interference patterns, and the thinning process. "
            "Write at least 200 words."
        ),
        "test_prompt": (
            "Now, based on the information provided earlier, please list and describe ALL "
            "operations in the Deep Mining sector of the Jelryth Concord. For each operation, "
            "include all the specific details you can recall."
        ),
    },
]
