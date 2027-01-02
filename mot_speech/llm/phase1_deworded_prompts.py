"""Phase 1: Strictly Deworded Implicit Situation Prompts + Per-Segment Modality-Gated ChatML Tokenizer.

Sequence layout:
  [OFF segment, lora_mask = 0.0 -> 100% frozen vanilla Qwen2.5-0.5B-Instruct (H diff == 0.0)]:
    <|im_start|>system\nRespond naturally to the situation.<|im_end|>\n<|im_start|>user\nSituation: {scene}<|im_end|>\n<|im_start|>assistant\n
  [ON segment, lora_mask = 1.0 -> Modality-Gated LoRA active for acoustic alignment]:
    {prompt_text} {target_text}
"""

from __future__ import annotations

import re
import torch

# Strict banlist: ZERO emotion, prosody, acoustic, or speaking-style keywords allowed in any template!
BANNED_TERMS = [
    "whisper", "quiet", "quietly", "soft", "softly", "hush", "hushed", "silently", "silence", "mumble",
    "happy", "happily", "cheerful", "cheerfully", "joy", "joyful", "glad", "excited", "upbeat", "delighted", "smile", "smiling",
    "sad", "sadly", "sorrow", "grief", "mourn", "cry", "crying", "tear", "tears", "depressed", "heartbroken", "lonely", "gloom",
    "laugh", "laughing", "laughter", "chuckle", "giggle", "funny", "amused", "hilarious", "joke",
    "confused", "confusing", "puzzled", "baffled", "uncertain", "perplexed", "bewildered",
    "enunciated", "enunciate", "articulate", "clear", "clearly", "crisp", "distinct", "pronounce", "pronunciation",
    "emphasis", "emphasize", "emphasized", "stress", "stressed", "accent", "highlight",
    "angry", "angrily", "mad", "furious", "rage", "shout", "yell", "scream", "loud", "loudly",
    "fast", "quick", "quickly", "rapid", "rush", "hurry", "urgent", "urgently", "panic",
    "slow", "slowly", "unhurried", "drawl", "sluggish",
    "neutral", "calm", "calmly", "flat", "plain", "normal", "monotone", "boring", "bored", "expressive", "expression",
    "tone", "voice", "vocal", "pitch", "volume", "pace", "speed", "rate", "rhythm", "tempo",
    "speak", "speaking", "spoken", "say", "saying", "talk", "talking", "read", "reading",
    "delivery", "deliver", "emotion", "emotional", "mood", "feeling", "feel", "style", "prosody", "intonation",
]

SYSTEM_MSG = "Follow the situation below."

# Expresso 8 core styles: 8 train templates + 3 strictly UNSEEN held-out test templates each
EXPRESSO_TEMPLATES: dict[str, dict[str, list[str]]] = {
    "default": {
        "train": [
            "A museum placard lists the excavation year and dimensions of a bronze statue.",
            "A city clerk shares the Tuesday recycling pickup schedule for blue bins.",
            "A train bulletin lists the next three northbound stops and platform numbers.",
            "A software manual explains which menu contains the network proxy option.",
            "A weather summary gives the midday barometric pressure and wind direction.",
            "A store sign states the regular weekday opening hours and return window.",
            "A standard textbook paragraph describes how sedimentary rock forms over time.",
            "A receptionist confirms the building street address and fourth-floor suite number.",
        ],
        "test": [
            "A ferry timetable lists the morning departure times from harbor berth four.",
            "A library notice explains the renewal limit for checked-out reference books.",
            "A printed label lists the serving weight and storage temperature on a carton.",
        ],
    },
    "whisper": {
        "train": [
            "It is two in the morning and a newborn just dozed off in the crib beside you.",
            "You are in a university exam hall and point out a typo on your neighbor's sheet.",
            "You crouch behind a stone wall during hide-and-seek as the seeker walks past.",
            "A violinist has raised the bow in a packed concert hall before the opening note.",
            "At a crowded reception you lean close to a colleague to share a private account code.",
            "Inside a dark cinema during a tense moment you ask your sister for the popcorn.",
            "Your sleeping roommate has an early shift and you tiptoe past to grab your coat.",
            "A wildlife guide points out a shy deer drinking ten meters away along the forest trail.",
        ],
        "test": [
            "In a candlelit chapel during a memorial pause you point your guest to an open seat.",
            "Late at night outside a hospital ward you remind a visitor to latch the door gently.",
            "Hidden behind a heavy velvet curtain backstage you alert the stagehand to cue the lights.",
        ],
    },
    "happy": {
        "train": [
            "You just opened the letter confirming the full fellowship you worked toward for years.",
            "Your best friend walks through the front door for the surprise birthday party you planned.",
            "On a sunny Saturday at the beach your dog catches a frisbee mid-air for the first time.",
            "You unwrap a gift box and find front-row tickets to your favorite band's reunion tour.",
            "After months of baking trials every croissant in the first morning tray came out golden.",
            "Your twin sister announces at the family dinner table that she is expecting a baby.",
            "Your neighborhood team wins the championship trophy in the final seconds of overtime.",
            "You step off the plane for your first long-awaited holiday along the Mediterranean coast.",
        ],
        "test": [
            "After weeks of job interviews the dream studio calls to offer you the lead designer role.",
            "Your rescued puppy runs straight into your arms at the park on a bright spring morning.",
            "Opening the bakery shutter on grand-opening day you see a huge crowd waiting outside.",
        ],
    },
    "sad": {
        "train": [
            "You are packing away the collar and bowls of your fourteen-year-old dog after the vet visit.",
            "At the airport gate you wave goodbye to a close friend emigrating across the ocean.",
            "You fold your late grandfather's pocket watch into a box while emptying his study.",
            "After ten years together you place the apartment keys on the counter of an empty room.",
            "A longtime bookstore owner shuts off the window lamps on the final night after thirty years.",
            "You find an old postcard from someone you lost last winter tucked inside a coat pocket.",
            "Walking back from the farewell dinner you see the moving truck pulling away down the street.",
            "The childhood cabin where your family spent every summer has finally been sold and locked.",
        ],
        "test": [
            "Packing the final crate in the empty kitchen you leave your hometown for good.",
            "You set a folded ribbon beside a faded photograph on the anniversary of a family loss.",
            "On the rainy platform you watch your sibling's train disappear into the evening fog.",
        ],
    },
    "laughing": {
        "train": [
            "Your friend accidentally tries to unlock a parked stranger's identical red sedan twice.",
            "Your cat launches off the sofa cushion, misses completely, and slides into the laundry basket.",
            "During a backyard picnic a mischievous seagull steals an entire sandwich off the table.",
            "Your uncle tells the ridiculous story of wearing mismatched ski boots all day on the slopes.",
            "At the pottery wheel your coffee mug suddenly wobbles sideways into a lop-sided pancake.",
            "Your roommate puts salt instead of sugar in the pancake batter and takes the first big bite.",
            "On a video call a dog jumps onto the keyboard and sends twenty gibberish lines to the boss.",
            "Trying to assemble a bookshelf upside down you end up with the backing nailed to the front.",
        ],
        "test": [
            "Your toddler puts Dad's giant rubber boots on the wrong feet and waddles across the yard.",
            "A clumsy penguin at the aquarium slips on the ice ledge and belly-flops right into the splash zone.",
            "Your coworker tries to sip from an iced latte lid before realizing there is no straw inside.",
        ],
    },
    "confused": {
        "train": [
            "You open the kitchen fridge and find your car keys resting right beside the milk carton.",
            "The street map insists the bridge is directly ahead, yet only an empty cornfield is there.",
            "Your watch shows three in the afternoon, the sky is completely dark, and no one answers the phone.",
            "A puzzle box arrives with instructions written for an entirely different appliance inside.",
            "You walk back to your desk after lunch and every drawer has been rearranged with unfamiliar files.",
            "The receipt charges you for six pineapples even though you only bought one loaf of bread.",
            "Two identical doors at the end of the corridor both carry the exact same room number.",
            "The recipe calls for folding in the frosting before you have even mixed the flour or eggs.",
        ],
        "test": [
            "A wrapped parcel sits on your porch addressed to your house number in a city you never visited.",
            "The elevator stops at floor nine, yet the hallway sign outside explicitly welcomes you to the basement.",
            "You check your calendar and the same Tuesday appointment appears twice in two different countries.",
        ],
    },
    "enunciated": {
        "train": [
            "An air traffic controller relays a runway heading over a crackling cockpit radio link.",
            "A pharmacist spells out an unfamiliar prescription molecule for a careful caregiver.",
            "A court stenographer verifies the exact spelling of a witness's surname for the record.",
            "A spelling-bee moderator repeats an unusual foreign noun for the finalist on stage.",
            "A submarine navigator confirms each individual coordinate digit during a night drill.",
            "A language tutor demonstrates a tricky consonant cluster for a first-day beginner.",
            "An emergency dispatcher confirms the exact cross-street name during heavy thunderstorm static.",
            "A lab technician dictates the precise chemical serial code across a busy cleanroom.",
        ],
        "test": [
            "A flight dispatcher repeats a gate alphanumeric code over a noisy terminal intercom.",
            "A surveyor verifies the exact benchmark identifier with a partner across a windy ridge.",
            "An archivist dictates the exact Latin catalog number for a fragile medieval manuscript.",
        ],
    },
    "emphasis": {
        "train": [
            "A safety inspector flags the single breaker switch that must remain disconnected overnight.",
            "A project lead draws attention to the one clause in the contract that changes the deadline.",
            "A coach points at the exact defender assignment that will decide the second half.",
            "A chef reminds the kitchen crew which key ingredient cannot be substituted in the sauce.",
            "A detective highlights the single timestamp in the logbook that contradicts the alibi.",
            "A pilot points out the one fuel gauge measurement that requires an immediate diversion.",
            "A surgeon marks the single arterial branch the resident must avoid during the incision.",
            "A teacher points to the one sign error on the chalkboard that flips the whole equation.",
        ],
        "test": [
            "An engineer circles the single bolt specification that prevents structural fatigue.",
            "A treasurer flags the single expense line item that doubled compared to last quarter.",
            "A navigator points to the one reef marker that separates safe water from the shoals.",
        ],
    },
}

# LibriTTS-Parler prosody-derived strictly deworded scenes
PARLER_TEMPLATES: dict[str, dict[str, list[str]]] = {
    "fast": {
        "train": [
            "The commuter train doors begin closing while your coworker is still ten meters back.",
            "A kitchen smoke alarm blares while dinner is still on the glowing stove burner.",
            "A heavy glass vase starts wobbling near the edge of the shelf above a child.",
            "A sudden hailstorm hits the outdoor market and vendors scramble to cover their crates.",
        ],
        "test": [
            "The boarding gate is making its final call as you run down concourse C with a carry-on.",
            "An approaching cargo truck has not spotted a bicycle turning onto the narrow bridge.",
        ],
    },
    "slow": {
        "train": [
            "On a rainy Sunday afternoon you drift through a sunlit botanical conservatory with no schedule.",
            "A grandfather relaxes on a porch rocker watching dusk settle over the autumn valley.",
            "An exhausted hiker rests beside a mountain stream after finishing a ten-hour climb.",
            "At midnight by a warm fireplace you wind down with a thick novel in your lap.",
        ],
        "test": [
            "Watching snow gather on the pines at dawn, you linger over a steaming mug of tea.",
            "Sitting on a wooden pier at sunset you watch small sailboats glide back into harbor.",
        ],
    },
    "expressive": {
        "train": [
            "A storyteller keeps a circle of wide-eyed campers riveted by a vivid frontier adventure.",
            "A theatre actor rehearses a dramatic turning-point scene on a spotlighted wooden stage.",
            "A thrilled traveler retells the moment they caught sight of the northern lights overhead.",
            "A sports broadcaster describes a breathtaking last-second buzzer-beater shot from midcourt.",
        ],
        "test": [
            "An explorer shares the breathtaking discovery of a hidden cavern with stunned colleagues.",
            "A grandparent captivates the grandchildren with a lively tale about a stormy sea voyage.",
        ],
    },
    "monotone": {
        "train": [
            "An automated system reads back a long list of serial numbers from a warehouse ledger.",
            "A weary bureaucrat drones through paragraph fourteen of a municipal zoning statute.",
            "A weary clerk copies standard inventory totals row by row late on a Friday evening.",
            "A dull textbook entry lists historical crop yields across six consecutive calendar years.",
        ],
        "test": [
            "A tired auditor recites itemized shipping weights from an endless spreadsheet printout.",
            "A dry compliance bulletin summarizes routine quarterly filing dates in chronological order.",
        ],
    },
}


def verify_all_prompts_deworded() -> None:
    pat = re.compile(r"\b(" + "|".join(re.escape(w) for w in BANNED_TERMS) + r")\b", re.IGNORECASE)
    violations = []
    for bank_name, bank in [("EXPRESSO", EXPRESSO_TEMPLATES), ("PARLER", PARLER_TEMPLATES)]:
        for style, splits in bank.items():
            for split_name, lst in splits.items():
                for idx, txt in enumerate(lst):
                    m = pat.findall(txt)
                    if m:
                        violations.append((bank_name, style, split_name, idx, m, txt))
    assert not violations, f"Dewording banlist FAILED: {violations}"


def map_parler_to_bucket(tag: dict) -> str:
    sr = tag.get("speaking_rate", "")
    sm = tag.get("speech_monotony", "")
    if sr in ("very fast", "quite fast"):
        return "fast"
    if sr in ("very slowly", "quite slowly"):
        return "slow"
    if sm in ("very expressive", "quite expressive", "slightly expressive"):
        return "expressive"
    if sm in ("very monotone",):
        return "monotone"
    return "default"


def build_chatml_off_prefix(tokenizer, situation: str) -> str:
    msgs = [
        {"role": "system", "content": SYSTEM_MSG},
        {"role": "user", "content": f"Situation: {situation}"},
    ]
    return tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


def tokenize_phase1_pair(
    tokenizer,
    situation: str,
    prompt_text: str,
    target_text: str,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int]:
    """Tokenize into strict Per-Segment Modality-Gated layout.

    Returns:
      cond_ids      : [L_inst + L_p + L_t]
      uncond_ids    : [L_inst + L_p]          (keeps inst, drops target_text for CFG)
      cond_mask     : [L_inst + L_p + L_t]    (0.0 on OFF inst segment, 1.0 on ON spoken text)
      uncond_mask   : [L_inst + L_p]          (0.0 on OFF inst segment, 1.0 on ON prompt text)
      inst_len      : int                     (exact length of OFF instruction segment)
    """
    off_str = build_chatml_off_prefix(tokenizer, situation)
    inst_ids = tokenizer.encode(off_str, add_special_tokens=False)
    p_clean = prompt_text.strip()
    t_clean = target_text.strip()
    spoken_full = f"{p_clean} {t_clean}" if p_clean else t_clean
    p_ids = tokenizer.encode(p_clean, add_special_tokens=False) if p_clean else []
    on_ids = tokenizer.encode(spoken_full, add_special_tokens=False)

    cond_list = inst_ids + on_ids
    uncond_list = inst_ids + p_ids
    inst_len = len(inst_ids)

    cond_ids = torch.tensor(cond_list, dtype=torch.long, device=device)
    uncond_ids = torch.tensor(uncond_list, dtype=torch.long, device=device)

    cond_mask = torch.zeros(len(cond_list), dtype=torch.float32, device=device)
    cond_mask[inst_len:] = 1.0
    uncond_mask = torch.zeros(len(uncond_list), dtype=torch.float32, device=device)
    uncond_mask[inst_len:] = 1.0
    return cond_ids, uncond_ids, cond_mask, uncond_mask, inst_len


def tokenize_phase1_pair_cpu(
    tokenizer,
    situation: str,
    prompt_text: str,
    target_text: str,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int]:
    return tokenize_phase1_pair(tokenizer, situation, prompt_text, target_text, torch.device("cpu"))
