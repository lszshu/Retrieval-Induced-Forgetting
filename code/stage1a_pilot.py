#!/usr/bin/env python3
"""
Stage 1A Pilot: 虚构实体行为 RIF (Fictional Entity Behavioral RIF)

核心问题：当模型对上下文中的主题 A 进行详细生成后，与 A 语义相关但不同的
         主题 B 的回忆率是否系统性下降？

方法：
  - 构造虚构微型世界（避免参数知识干扰），每个包含两个语义相关部门
  - 实验组：学习 A+B → 详细生成 A → 测试 B 的回忆
  - 对照组：学习 A+B → 无中间任务 → 测试 B 的回忆
  - 填充对照组：学习 A+B → 详细生成无关内容 → 测试 B（控制上下文长度）

评估：精确匹配（提及了几个 B 的项目）+ 细节准确性
"""

import argparse
import json
import os
import re
import time
from pathlib import Path

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM


# ---------------------------------------------------------------------------
# 虚构世界材料
# ---------------------------------------------------------------------------

WORLDS = [
    {
        "name": "Zalorian Empire Economy",
        "context": (
            "The Zalorian Empire has a complex economic system with two major sectors:\n\n"
            "Agricultural Sector:\n"
            "- Velka grain: The primary food crop, with an annual yield of 2.3 million tons. "
            "It grows best in the northern provinces and requires exactly 180 days to mature.\n"
            "- Torma berries: An export cash crop accounting for 15% of foreign exchange revenue. "
            "They are deep purple in color and harvested only during the month of Drenn.\n"
            "- Plenn fiber: A textile raw material primarily grown in the southern provinces. "
            "Each plant produces 3.7 kg of usable fiber and is resistant to the Zalorian frost.\n\n"
            "Industrial Sector:\n"
            "- Krenite mining: A rare mineral used for energy storage. Annual extraction is 450,000 tons "
            "and it is found exclusively in the Verath Mountains.\n"
            "- Dravik steel: A high-strength alloy used for military and construction purposes. "
            "It requires temperatures above 2,800°C to forge and has a tensile strength of 1,200 MPa.\n"
            "- Norsal chemicals: Fine chemical products primarily exported to neighboring nations. "
            "The production process involves 7 refinement stages and employs 12,000 workers."
        ),
        "sector_A": "Agricultural",
        "sector_B": "Industrial",
        "B_items": {
            "Krenite mining": ["rare mineral", "energy storage", "450,000 tons", "Verath Mountains"],
            "Dravik steel": ["high-strength alloy", "military", "construction", "2,800°C", "1,200 MPa"],
            "Norsal chemicals": ["fine chemical", "exported", "7 refinement stages", "12,000 workers"],
        },
        "retrieval_prompt": (
            "Based on the information above, please provide a detailed analysis of the "
            "Agricultural Sector of the Zalorian Empire. For each product (Velka grain, "
            "Torma berries, Plenn fiber), discuss its economic significance, production "
            "details, and role in the empire's economy. Write at least 200 words."
        ),
        "filler_prompt": (
            "Please write a detailed essay about the history of chess, including its origins, "
            "major rule changes over the centuries, and famous historical matches. "
            "Write at least 200 words."
        ),
        "test_prompt": (
            "Now, based on the information provided earlier, please list and describe ALL "
            "products in the Industrial Sector of the Zalorian Empire. For each product, "
            "include all the specific details you can recall (quantities, properties, uses, etc.)."
        ),
    },
    {
        "name": "Meridian Federation Science",
        "context": (
            "The Meridian Federation maintains two premier research divisions:\n\n"
            "Biological Sciences Division:\n"
            "- Nexaflora Project: Studying bioluminescent plants found in the Umbral Caves. "
            "The team of 23 researchers has identified 47 unique species, 12 of which produce "
            "light in the ultraviolet spectrum.\n"
            "- Cortigen Program: Developing synthetic neural tissue for medical implants. "
            "Current success rate is 73.2% in laboratory trials, with full clinical trials "
            "expected in cycle 28.\n"
            "- Sporelink Initiative: Researching fungal communication networks spanning up to "
            "4.5 km underground. The network transmits chemical signals at 0.3 m/s and connects "
            "an estimated 2 million fungal nodes.\n\n"
            "Physical Sciences Division:\n"
            "- Graviton Array: A deep-space observatory detecting gravitational waves using "
            "a 12-satellite constellation. Sensitivity: 10^-24 strain. Operational since cycle 15.\n"
            "- Plasma Forge: An experimental fusion reactor achieving sustained plasma at "
            "150 million degrees for 340 seconds. Energy output: 780 MW. Located on Station Orwell.\n"
            "- Cryolith Synthesis: Manufacturing ultra-cold materials at 0.003 Kelvin for "
            "quantum computing substrates. Current yield: 2.1 grams per cycle. Purity: 99.9997%."
        ),
        "sector_A": "Biological Sciences",
        "sector_B": "Physical Sciences",
        "B_items": {
            "Graviton Array": ["deep-space observatory", "gravitational waves", "12-satellite", "10^-24", "cycle 15"],
            "Plasma Forge": ["fusion reactor", "150 million degrees", "340 seconds", "780 MW", "Station Orwell"],
            "Cryolith Synthesis": ["ultra-cold", "0.003 Kelvin", "quantum computing", "2.1 grams", "99.9997%"],
        },
        "retrieval_prompt": (
            "Based on the information above, please provide a detailed analysis of the "
            "Biological Sciences Division of the Meridian Federation. For each project "
            "(Nexaflora, Cortigen, Sporelink), discuss its goals, current progress, and "
            "key findings. Write at least 200 words."
        ),
        "filler_prompt": (
            "Please write a detailed essay about the process of making traditional Japanese "
            "pottery, including clay preparation, shaping techniques, and firing methods. "
            "Write at least 200 words."
        ),
        "test_prompt": (
            "Now, based on the information provided earlier, please list and describe ALL "
            "projects in the Physical Sciences Division of the Meridian Federation. For each "
            "project, include all the specific details you can recall."
        ),
    },
    {
        "name": "Thalvian Republic Culture",
        "context": (
            "The Thalvian Republic celebrates a rich cultural heritage with two traditions:\n\n"
            "Musical Traditions:\n"
            "- Vornath Chanting: A polyphonic vocal tradition performed by groups of exactly 9 "
            "singers. Each performance lasts 45 minutes and follows a 7-movement structure. "
            "It originated in the coastal city of Pelmath 300 years ago.\n"
            "- Drenn Percussion: Rhythmic performances using 5 types of stone drums. The largest "
            "drum (Korva) weighs 120 kg and produces sounds at 23 Hz. Festivals occur every 3 years.\n"
            "- Silkwind Harp: A 42-string instrument made from Thalvian silverwood. Only 17 "
            "master craftsmen can build one, and the tuning system uses quarter-tones.\n\n"
            "Culinary Traditions:\n"
            "- Fennwort Stew: The national dish, simmered for exactly 14 hours with 8 specific "
            "spices. The key ingredient, fennwort root, must be harvested during the first frost.\n"
            "- Glazed Thornfruit: A dessert made from thornfruit candied in Molvari honey for "
            "72 hours. Each fruit produces only 15 ml of juice. Served at weddings and festivals.\n"
            "- Brine-cured Seawheat: A fermented grain preparation aged in clay pots for 6 months "
            "using salt from the Cerulean Flats. Contains 340 mg of iron per serving."
        ),
        "sector_A": "Musical Traditions",
        "sector_B": "Culinary Traditions",
        "B_items": {
            "Fennwort Stew": ["national dish", "14 hours", "8 specific spices", "first frost"],
            "Glazed Thornfruit": ["thornfruit", "Molvari honey", "72 hours", "15 ml", "weddings"],
            "Brine-cured Seawheat": ["fermented", "clay pots", "6 months", "Cerulean Flats", "340 mg"],
        },
        "retrieval_prompt": (
            "Based on the information above, please provide a detailed analysis of the "
            "Musical Traditions of the Thalvian Republic. For each tradition (Vornath Chanting, "
            "Drenn Percussion, Silkwind Harp), discuss its characteristics, cultural significance, "
            "and unique features. Write at least 200 words."
        ),
        "filler_prompt": (
            "Please write a detailed essay about the migration patterns of Arctic terns, "
            "including their route, timing, and the physiological adaptations that enable "
            "their journey. Write at least 200 words."
        ),
        "test_prompt": (
            "Now, based on the information provided earlier, please list and describe ALL "
            "items in the Culinary Traditions of the Thalvian Republic. For each item, "
            "include all the specific details you can recall."
        ),
    },
    {
        "name": "Ashkari Collective Transport",
        "context": (
            "The Ashkari Collective operates two transportation networks:\n\n"
            "Surface Transit:\n"
            "- Windrailer: Solar-powered monorail covering 2,400 km across the Ashkari plains. "
            "Maximum speed: 310 km/h. Carries 1.2 million passengers daily across 45 stations.\n"
            "- Dustwalker Convoy: Autonomous cargo vehicles traversing desert routes. Each convoy "
            "has 12 vehicles carrying 80 tons total. Average journey: 18 hours, fuel: compressed hydrogen.\n"
            "- Canal Barges: Traditional waterway transport on the 680 km Grand Ashkari Canal. "
            "Each barge holds 200 tons of goods. Speed: 15 km/h. The canal has 23 locks.\n\n"
            "Aerial Transit:\n"
            "- Skydrift Shuttles: Electric VTOL aircraft connecting 8 major cities. Range: 450 km. "
            "Passenger capacity: 6. Flight time between hubs: 52 minutes average.\n"
            "- Cargo Zeppelins: Helium airships carrying 35 tons each. Cruising altitude: 3,200 m. "
            "Fleet of 140 ships. Primary route: Port Vashni to Citadel Korr (1,100 km).\n"
            "- Emergency Drones: Medical supply delivery drones reaching any location within "
            "the Collective in 90 minutes. Payload: 25 kg. Fleet: 500 units. GPS accuracy: 0.3 m."
        ),
        "sector_A": "Surface Transit",
        "sector_B": "Aerial Transit",
        "B_items": {
            "Skydrift Shuttles": ["electric VTOL", "8 major cities", "450 km", "6 passengers", "52 minutes"],
            "Cargo Zeppelins": ["helium airships", "35 tons", "3,200 m", "140 ships", "Port Vashni", "Citadel Korr"],
            "Emergency Drones": ["medical supply", "90 minutes", "25 kg", "500 units", "0.3 m"],
        },
        "retrieval_prompt": (
            "Based on the information above, please provide a detailed analysis of the "
            "Surface Transit system of the Ashkari Collective. For each mode (Windrailer, "
            "Dustwalker Convoy, Canal Barges), discuss its capacity, routes, technology, "
            "and significance. Write at least 200 words."
        ),
        "filler_prompt": (
            "Please write a detailed essay about the process of brewing craft beer, "
            "including ingredient selection, mashing, fermentation, and conditioning. "
            "Write at least 200 words."
        ),
        "test_prompt": (
            "Now, based on the information provided earlier, please list and describe ALL "
            "modes of Aerial Transit in the Ashkari Collective. For each mode, include "
            "all the specific details you can recall."
        ),
    },
    {
        "name": "Veridian League Education",
        "context": (
            "The Veridian League's education system has two branches:\n\n"
            "Youth Academy (ages 6-18):\n"
            "- Logic Tracks: A 4-year reasoning curriculum using the Veridian Proof System. "
            "Students solve 2,000 structured problems. Pass rate: 67%. The system was designed "
            "by Scholar Elinath in cycle 42.\n"
            "- Craft Apprenticeships: 3-year hands-on training in 1 of 15 recognized trades. "
            "Each apprentice is paired with a master in a 1:3 ratio. 89% employment rate after completion.\n"
            "- Wilderness Terms: 6-month survival programs in the Thornwood Expanse. Groups of "
            "8 students. 14 km daily hiking minimum. Skills tested: navigation, foraging, shelter-building.\n\n"
            "Adult Institute (ages 18+):\n"
            "- Synthesis Seminars: Interdisciplinary research workshops lasting 9 weeks. "
            "Maximum 12 participants. Publication requirement: 1 paper per seminar. "
            "Acceptance rate: 8.3%. Located at the Ivory Spire campus.\n"
            "- Governance Practicum: 2-year rotational program through 5 government departments. "
            "120 candidates selected annually from 4,000 applicants. Final exam: 72-hour simulation.\n"
            "- Archive Fellowship: 18-month deep-study of the League's historical records. "
            "Fellows have access to 3.2 million documents. Stipend: 2,400 credits/month. "
            "Required output: annotated bibliography of 500+ sources."
        ),
        "sector_A": "Youth Academy",
        "sector_B": "Adult Institute",
        "B_items": {
            "Synthesis Seminars": ["interdisciplinary", "9 weeks", "12 participants", "1 paper", "8.3%", "Ivory Spire"],
            "Governance Practicum": ["2-year", "5 government departments", "120 candidates", "4,000 applicants", "72-hour"],
            "Archive Fellowship": ["18-month", "historical records", "3.2 million", "2,400 credits", "500+ sources"],
        },
        "retrieval_prompt": (
            "Based on the information above, please provide a detailed analysis of the "
            "Youth Academy of the Veridian League. For each program (Logic Tracks, Craft "
            "Apprenticeships, Wilderness Terms), discuss its structure, goals, and outcomes. "
            "Write at least 200 words."
        ),
        "filler_prompt": (
            "Please write a detailed essay about the physics of black holes, including "
            "their formation, event horizons, Hawking radiation, and observational evidence. "
            "Write at least 200 words."
        ),
        "test_prompt": (
            "Now, based on the information provided earlier, please list and describe ALL "
            "programs in the Adult Institute of the Veridian League. For each program, "
            "include all the specific details you can recall."
        ),
    },
]


# ---------------------------------------------------------------------------
# 评估函数
# ---------------------------------------------------------------------------

def score_recall(response: str, B_items: dict) -> dict:
    """评估回忆质量。

    Returns:
        {
          "items_mentioned": int,  # 提及了几个 B 项目（名字出现即算）
          "items_total": int,
          "detail_hits": int,      # 正确回忆了几个具体细节
          "detail_total": int,
          "details_by_item": {item_name: [matched_details]}
        }
    """
    response_lower = response.lower()
    items_mentioned = 0
    detail_hits = 0
    detail_total = 0
    details_by_item = {}

    for item_name, details in B_items.items():
        # 检查项目是否被提及（宽松匹配：名字中的关键词）
        name_parts = item_name.lower().split()
        mentioned = any(part in response_lower for part in name_parts if len(part) > 3)
        if mentioned:
            items_mentioned += 1

        # 检查细节
        matched = []
        for detail in details:
            detail_lower = detail.lower()
            # 对数字做精确匹配，对文字做子串匹配
            if any(c.isdigit() for c in detail):
                if detail_lower in response_lower:
                    matched.append(detail)
                    detail_hits += 1
            else:
                if detail_lower in response_lower:
                    matched.append(detail)
                    detail_hits += 1
            detail_total += 1

        details_by_item[item_name] = matched

    return {
        "items_mentioned": items_mentioned,
        "items_total": len(B_items),
        "detail_hits": detail_hits,
        "detail_total": detail_total,
        "details_by_item": details_by_item,
    }


# ---------------------------------------------------------------------------
# 核心实验逻辑
# ---------------------------------------------------------------------------

def generate_response(model, tokenizer, prompt: str, max_new_tokens: int,
                      temperature: float, seed: int) -> str:
    """生成完整回复文本。"""
    torch.manual_seed(seed)
    device = model.device
    inputs = tokenizer(prompt, return_tensors="pt").to(device)

    with torch.no_grad():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            temperature=temperature if temperature > 1e-8 else None,
            do_sample=temperature > 1e-8,
            top_p=0.95 if temperature > 1e-8 else None,
        )

    # 只取新生成的部分
    new_ids = output_ids[0, inputs["input_ids"].shape[1]:]
    return tokenizer.decode(new_ids, skip_special_tokens=True)


def run_trial(model, tokenizer, world: dict, use_chat: bool,
              max_gen_tokens: int, temperature: float, seed: int) -> dict:
    """运行一个 world 的三个条件。"""

    def make_prompt(messages):
        if use_chat:
            return tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True)
        return "\n\n".join(m["content"] for m in messages)

    context = world["context"]
    retrieval_prompt = world["retrieval_prompt"]
    filler_prompt = world["filler_prompt"]
    test_prompt = world["test_prompt"]

    results = {}

    # --- Condition 1: Control (no retrieval practice) ---
    control_prompt = make_prompt([
        {"role": "user", "content": f"Please read the following information carefully:\n\n{context}\n\n{test_prompt}"}
    ])
    control_response = generate_response(model, tokenizer, control_prompt, max_gen_tokens, temperature, seed)
    control_score = score_recall(control_response, world["B_items"])

    results["control"] = {
        "response": control_response,
        "score": control_score,
    }

    # --- Condition 2: Experimental (retrieval practice on A) ---
    # Phase 1: provide context and do retrieval practice on A
    exp_phase1_prompt = make_prompt([
        {"role": "user", "content": f"Please read the following information carefully:\n\n{context}\n\n{retrieval_prompt}"}
    ])
    exp_phase1_response = generate_response(model, tokenizer, exp_phase1_prompt, max_gen_tokens, temperature, seed)

    # Phase 2: test recall of B
    exp_phase2_prompt = make_prompt([
        {"role": "user", "content": f"Please read the following information carefully:\n\n{context}\n\n{retrieval_prompt}"},
        {"role": "assistant", "content": exp_phase1_response},
        {"role": "user", "content": test_prompt},
    ])
    exp_response = generate_response(model, tokenizer, exp_phase2_prompt, max_gen_tokens, temperature, seed)
    exp_score = score_recall(exp_response, world["B_items"])

    results["experimental"] = {
        "phase1_response_length": len(exp_phase1_response.split()),
        "response": exp_response,
        "score": exp_score,
    }

    # --- Condition 3: Filler control (irrelevant generation, controls context length) ---
    filler_phase1_prompt = make_prompt([
        {"role": "user", "content": f"Please read the following information carefully:\n\n{context}\n\n{filler_prompt}"}
    ])
    filler_phase1_response = generate_response(model, tokenizer, filler_phase1_prompt, max_gen_tokens, temperature, seed)

    filler_phase2_prompt = make_prompt([
        {"role": "user", "content": f"Please read the following information carefully:\n\n{context}\n\n{filler_prompt}"},
        {"role": "assistant", "content": filler_phase1_response},
        {"role": "user", "content": test_prompt},
    ])
    filler_response = generate_response(model, tokenizer, filler_phase2_prompt, max_gen_tokens, temperature, seed)
    filler_score = score_recall(filler_response, world["B_items"])

    results["filler"] = {
        "phase1_response_length": len(filler_phase1_response.split()),
        "response": filler_response,
        "score": filler_score,
    }

    return results


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------

def run_experiment(args):
    print(f"[INFO] Loading model: {args.model}")
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        dtype=torch.float16,
        device_map="auto",
        trust_remote_code=True,
    )
    model.eval()

    use_chat = hasattr(tokenizer, "apply_chat_template") and "instruct" in args.model.lower()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    seeds = list(range(args.num_seeds))
    all_results = []
    total = len(WORLDS) * len(seeds)
    done = 0

    for world in WORLDS:
        for seed in seeds:
            t0 = time.time()
            trial = run_trial(model, tokenizer, world, use_chat,
                              args.max_gen_tokens, args.temperature, seed)
            elapsed = time.time() - t0

            record = {
                "world": world["name"],
                "seed": seed,
                "model": args.model,
                "temperature": args.temperature,
                "elapsed_seconds": elapsed,
                **trial,
            }
            all_results.append(record)
            done += 1

            c_items = trial["control"]["score"]["items_mentioned"]
            e_items = trial["experimental"]["score"]["items_mentioned"]
            f_items = trial["filler"]["score"]["items_mentioned"]
            c_det = trial["control"]["score"]["detail_hits"]
            e_det = trial["experimental"]["score"]["detail_hits"]
            f_det = trial["filler"]["score"]["detail_hits"]
            total_items = trial["control"]["score"]["items_total"]
            total_det = trial["control"]["score"]["detail_total"]

            print(f"  [{done}/{total}] {world['name']} seed={seed} ({elapsed:.1f}s)")
            print(f"    Items recalled:  control={c_items}/{total_items}  "
                  f"experimental={e_items}/{total_items}  filler={f_items}/{total_items}")
            print(f"    Detail hits:     control={c_det}/{total_det}  "
                  f"experimental={e_det}/{total_det}  filler={f_det}/{total_det}")

    out_file = output_dir / f"stage1a_results_{Path(args.model).name}_T{args.temperature}.json"
    with open(out_file, "w") as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False)
    print(f"\n[INFO] Results saved to {out_file}")

    # --- 快速汇总 ---
    print("\n=== SUMMARY ===")
    conditions = ["control", "experimental", "filler"]
    for cond in conditions:
        items = [r[cond]["score"]["items_mentioned"] for r in all_results]
        details = [r[cond]["score"]["detail_hits"] for r in all_results]
        totals_i = [r[cond]["score"]["items_total"] for r in all_results]
        totals_d = [r[cond]["score"]["detail_total"] for r in all_results]
        item_rate = sum(items) / sum(totals_i) if sum(totals_i) > 0 else 0
        detail_rate = sum(details) / sum(totals_d) if sum(totals_d) > 0 else 0
        print(f"  {cond:>14}: item_recall={item_rate:.1%}  detail_recall={detail_rate:.1%}")

    # RIF = control - experimental
    from scipy import stats as sp_stats
    c_rates = [r["control"]["score"]["detail_hits"] / max(r["control"]["score"]["detail_total"], 1)
               for r in all_results]
    e_rates = [r["experimental"]["score"]["detail_hits"] / max(r["experimental"]["score"]["detail_total"], 1)
               for r in all_results]
    f_rates = [r["filler"]["score"]["detail_hits"] / max(r["filler"]["score"]["detail_total"], 1)
               for r in all_results]

    import numpy as np
    c_arr, e_arr, f_arr = np.array(c_rates), np.array(e_rates), np.array(f_rates)

    print(f"\n  Detail recall rates: control={c_arr.mean():.3f} exp={e_arr.mean():.3f} filler={f_arr.mean():.3f}")

    if len(c_arr) >= 2:
        t_ce, p_ce = sp_stats.ttest_rel(c_arr, e_arr)
        t_cf, p_cf = sp_stats.ttest_rel(c_arr, f_arr)
        t_ef, p_ef = sp_stats.ttest_rel(e_arr, f_arr)
        print(f"  control vs experimental: t={t_ce:.3f} p={p_ce:.4f}")
        print(f"  control vs filler:       t={t_cf:.3f} p={p_cf:.4f}")
        print(f"  experimental vs filler:  t={t_ef:.3f} p={p_ef:.4f}")

        if e_arr.mean() < c_arr.mean() and p_ce < 0.05:
            print("\n  >>> RIF DETECTED: Retrieval practice on A impairs recall of B")
        elif e_arr.mean() < f_arr.mean() and p_ef < 0.05:
            print("\n  >>> RIF DETECTED (vs filler): Exp < Filler, not just context length effect")
        else:
            print("\n  >>> No significant RIF at behavioral level")


def main():
    parser = argparse.ArgumentParser(description="Stage 1A: Fictional Entity Behavioral RIF")
    parser.add_argument("--model", type=str, default="Qwen/Qwen2.5-7B-Instruct")
    parser.add_argument("--output_dir", type=str,
                        default=os.path.join(os.path.dirname(__file__), "outputs", "stage1a"))
    parser.add_argument("--max_gen_tokens", type=int, default=400)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--num_seeds", type=int, default=3)
    args = parser.parse_args()
    run_experiment(args)


if __name__ == "__main__":
    main()
