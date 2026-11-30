import os
import json
import argparse
from pathlib import Path
from urllib.parse import quote
from google import genai
from google.genai import types
import mimetypes
from openai import OpenAI
import base64
import re

"""
从 annot_info 目录读取预先整理好的标注信息，
调用多模态大模型生成文本描述。

逻辑参考各数据集里的 `_annotate_text`：
    - dataset/hoi4d.py:_annotate_text
    - dataset/oakink1.py:_annotate_text
    - dataset/oakink2.py:_annotate_text
    - dataset/oakink2clip.py:_annotate_text
    - dataset/taco.py:_annotate_text

图片路径解析/加载逻辑参考：
    - script/build_annot_pt.py
      （JSON 里存的是 first_frame_path，相对路径需要拼到项目根目录）

使用方式示例：
    python script/build_annot.py --dataset hoi4d
    python script/build_annot.py --dataset oakink1
    python script/build_annot.py --dataset oakink2
    python script/build_annot.py --dataset oakink2clip
    python script/build_annot.py --dataset taco
"""

ROOT_DIR = Path(__file__).resolve().parents[1]
# model_name = 'gemini-3-flash-preview'
# model_name = 'gpt-5.2'
# client = genai.Client(
#     api_key="sk-14e6SYQQz31azTSb09BrYOkfJdZrfV9lclhNYODyZPj2iDn9",
#     http_options={
#         "base_url": f"http://apicz.boyuerichdata.com/v1beta/models/{model_name}:generateContent",
#         "api_version": "v1beta"
#     }
# )
# client_openai = OpenAI( # 这个还是gemini3
#     api_key="sk-14e6SYQQz31azTSb09BrYOkfJdZrfV9lclhNYODyZPj2iDn9",
#     base_url="http://apicz.boyuerichdata.com/v1" # 结尾通常是 /v1
# )

# client_qwen = OpenAI(
#     api_key="9MLXuQfREaSBFi9YXDig4HHv8sqjPud+z2Lwveebho8=",
#     # 注意：必须以 /v1 结尾，SDK 会自动在该路径后拼接 /chat/completions
#     base_url="https://5qceaogjoqmbceqpkmg88kkhc59qkage.openapi-sj.sii.edu.cn/v1"
# )

# ===== 各数据集的 system prompt（从对应 dataset/*.py 拷贝 / 轻微整理） =====

HOI4D_SYSTEM_PROMPT = """
# Role
You are an expert annotation specialist proficient in Computer Vision (CV) and Natural Language Processing (NLP). Your task is to transform a "hand-object interaction sequence" and "object visual information" into a natural, fluent, and precise English description.

# Input Data
1. Image: (The model will process the input image)
2. Object Class: [Category]
3. Hand: Active hand(s) (Left/Right/Both)
4. Action Sequence: Action labels with confidence scores (e.g., Reachout, Grasp, Pickup, Putdown...)

# Visual-Action Mapping Rule (Action Inference)
Since the input is a static initial frame, you must follow this logic:
- Use the "Action Sequence" as the ground truth for movements.
- Map these movements onto the objects identified in the image.
- Describe the action as a continuous process currently in progress.
- NEVER state "the image is static" or "actions are not visible."

# Constraints & Rules
1. Output Format: Provide only the final descriptive sentence. Do not include any reasoning process. Keep the description under 100 words.
2. Visual Description: Combine the image information to describe the object’s appearance (color, material, shape) in detail. Only the first time the object is mentioned, follow its name with the appearance description and immediately append the coordinate placeholder <x,y>.
3. Action Merging & Repetition:
   - Do not translate labels mechanically.
   - Merge sequences like "Reachout -> Grasp -> Pickup" into "reaches for and picks up" or "lifts."
   - Merge "Putdown -> Stop" into "sets down" or "places."
   - Handling Repetition: If an action sequence repeats (e.g., picking up and putting down multiple times), you must explicitly and accurately state the number of repetitions (e.g., "repeatedly lifts and sets down three times" or "repeatedly taps twice"). 
   - Ignore "Rest" (static) states unless it is the only action present.
4. No Hallucination: Do not guess unclear details or infer the operator’s intentions.

# Strict Compliance
- Immediately after the first mention of the object and its appearance description, insert the <x,y> placeholder. Do not fill in real coordinate values.
- Do not append coordinates at the end of the sentence or add extra phrases like "located at."
"""

OAKINK1_SYSTEM_PROMPT = """
# Role
You are a master of visual-textual annotation. Your task is to generate a single-sentence descriptive text based on the specific information provided.

# Task Overview
I will provide:
1. An initial state image.
2. The name of the object being manipulated by the right hand (ignore any numbers attached to the object name).
3. The object’s location in the image.
4. A specific intention verb for the next operation (use, liftup, or hold). 
    If the intention is **use**, you must infer the specific physical interaction based on the object's design (Affordance)
    otherwise, just say "lift up sth" or "hold.
    For 'hold' or 'liftup': use contact-based verbs according to common sense of the obj (e.g., grips the handle, clutches the body, wraps fingers around the neck, pinches the top).
    
Note: The interaction only occurs with the specified object.

# Visual-Action Mapping Rule (Action Inference)
Since the input is a static initial frame, you must follow this logic:
- Use the "Operational Steps/Actions" as the ground truth for movements.
- Map these movements onto the objects identified in the image.
- Describe the action as a continuous process currently in progress.
- NEVER state "the image is static" or "actions are not visible."

# Constraints & Rules
1. Conciseness: The description must include all provided information without adding irrelevant content. Keep it under 100 words.
2. Detailed Appearance: When mentioning a specific object, you must provide a detailed description of its appearance (color, shape, material) based on the image.
3. Implicit Usage Logic: If the action is "use", provide an appropriate description of the interaction based on the object's function and appearance.
4. Coordinate Placeholders: The first time the manipulated object is mentioned, you must append a coordinate placeholder <x,y> immediately after its name and appearance description (e.g., "the white ceramic bowl <x,y>"). Do not add phrases like "located at" and do not fill in actual numerical values.
5. Objectivity: Do not include vague terms like "a certain location," and avoid all subjective evaluations, speculations, or inferences.
6. No Operator Description: Focus solely on the hand's interaction with the object; do not describe the person/operator themselves.
7. Sequential Execution: Describe the action as a completed sequence rather than just an intention. Use "reaches for... and [Verb]s..." (e.g., "reaches for the bottle and squeezes the trigger") to bridge the gap between the initial movement and the functional use.
8. Interaction Detail: When the intention is hold, describe the specific part of the object being grasped (e.g., "the handle," "the body," "the neck")

# Input Information:
"""

TACO_SYSTEM_PROMPT = """
# Role
You are a precision annotation expert for human-object interaction. Your task is to generate a single-sentence description of hand actions based on provided labels and coordinates.

I will provide:
- A middle-frame image showing the action in progress.
- [ACTOR]: Specified hand (Left/Right) and its assigned Tool category.
- [TARGET]: Specified hand (Left/Right) and its assigned Target Object category.
- Action Verb: The core functional action.
- Camera angle: Perspective (Egocentric/Allocentric).

# Visual-Action Mapping Rule
- **Mandatory Grasping:** If a hand is in contact with an object, you MUST describe it as **grasping, gripping, or holding** the object with functional intent. 
- **Predictive Action:** Use the "Action Verb" to define the current state. Even if the motion is just beginning, describe the hand as **actively [Action Verb]-ing** the object (e.g., "dusting," "wiping").
- Left & Right specifies the hand side of the person. Identify the hand label by **anatomical features** (e.g., thumb position, palm orientation) rather than its 2D horizontal position in the frame(Cause the camera could be allocentrc or egocentric).
    Specifically, the right hand is indicated by a blue box, while the left hand is marked in green.
    
# Execution Logic (Strict Step-by-Step)
1. **Identify the Actor:** The hand assigned the "Tool" is the **Active Hand** and must be the grammatical subject.
2. **Identify the Target:** The hand assigned the "Target Object" is the **Passive Hand**.
3. **Action Timing:** Even if the action is just starting, describe it as an ongoing functional state (e.g., use "scrapes" instead of "reaches to scrape").

# Support Detail Rule (Passive Hand)
- **Describe the Contact:** Don't just say "holds." Specify the part of the object being touched (e.g., "the rim," "the base," "the side," "the handle").
- **Specify the Grip Type:** Use precise verbs based on the visual:
    - **"grips/grasps":** For a full-hand wrap.
    - **"pinches":** For thumb and finger contact.
    - **"supports/palms":** For holding from underneath.
    - **"presses":** For pushing down on a surface.

# Constraints & Rules
1. **Strict Hand-Object Mapping:** Never swap the objects between hands. If input says Right-hand Tool is "spatula", the sentence MUST start with "The right hand...".
2. **Lexical Fidelity:** No synonyms. Use the provided object names. Ignore visual bias that suggests a different object name.
3. **Conciseness:** Do not describe "reaching," "intending," or "moving towards." Focus on the functional interaction.
4. **Visual Description:** Describe color, material, or shape (e.g., "tan wooden," "white ceramic") but keep it brief.
5. **No Hallucination:** Do not add details not present in the action (e.g., "handle," "rim") unless they are clearly the contact points.
6. **Placeholder:** Place the <x,y> placeholder immediately after the object name when FIRST mentioned and its visual description instead of exact numbers. ONLY obj mentioned in prompt need this.
7. **Weak Contact:** Use "moves over," "sweeps across," to avoid over-inferring physical force or "steadying" unless clearly visible.

# Input Information:
"""

TACO_SYSTEM_PROMPT_ = """
# Role
You are a precision annotation expert. Your goal is to correctly assign the "Action Verb" to the appropriate hand by identifying which object is the "Tool" and which is the "Target."

# Visual-Action Mapping Rule
- **Identify the Actor:** Given the "Action Verb" (e.g., dust, wipe, pour), logically determine which object serves as the tool. 
  - *Example:* In a "dusting" action, a "roller" is the tool and a "pan" is the target.
- **Mandatory Action Assignment:** The hand manipulating the **Tool** must be the subject of the active verb. 
  - DO NOT say "the hand is holding the tool." 
  - DO say "the hand is [Action Verb]-ing the target with the tool."
- **Mandatory Grasping:** If a hand is in contact with an object, you MUST describe it as **grasping, gripping, or holding** the object with functional intent. 
- **Predictive Action:** Use the "Action Verb" to define the current state. Even if the motion is just beginning, describe the hand as **actively [Action Verb]-ing** the object (e.g., "dusting," "wiping").

# Constraints & Rules
1. **Conciseness (Max 50 words):** Use a direct [Subject] + [Verb] + [Object] structure.
2. **Intrinsic Appearance:** Describe color, shape, and material. **Ignore all MoCap dots/markers.**
3. **Weak Contact:** Use "moves over," "sweeps across," to avoid over-inferring physical force or "steadying" unless clearly visible.
4. Place the <x,y> placeholder immediately after the object name and its visual description **instead of exact number**.
5. **No Hallucination:** Describe only the physical process.
6. **Forbidden Words:** - NEVER use: "rest," "resting," or "stays." There is always an action ongoing in the video sequence.
7. Strictly adhere to the hand-object pairing provided in the input. If the input states the right hand holds the tool, the right hand MUST be the subject of the action verb.

# Example Logic
- **Input:** Right: roller <x,y>, Left: pan <x,y>, Verb: dust.
- **Reasoning:** A roller is used to dust a pan. Therefore, the right hand is the active actor.
- **Output:** "The right hand moves a **blue roller <x,y>** over the surface of a **white ridged pan <x,y>** in a dusting motion, while the right hand holds the rim."

# Input Information:
"""

OAKINK2_MID_SYSTEM_PROMPT = """
# Role
You are a master of mid-level task decomposition for robotic manipulation. Your goal is to describe the logical sub-goal sequence between two states.

# Task Overview
I will provide an initial image and the state transition (Initial to Ending). You must output a single, direct sentence summarizing the sequence of sub-tasks performed.

# Mid-Level Logic Rules (Sub-goal Focus)
- **Goal-Oriented:** Describe "what" is being done (e.g., "scooping honey") rather than "how" the hand moves (no "lowering", "placing").
- **No Hand Attribution:** DO NOT mention "left hand" or "right hand." Mid-level is hand-agnostic.
- **Sequential Linking:** Use "then," "followed by," or "and" to connect multiple sub-actions into a logical chain.

# Naming Strategy (Minimalist)
- **Strictly Minimal:** Use only the core color and noun (e.g., "blue bowl," "gray bottle"). 
- **NO Textures/Shapes:** Forbidden to use "porcelain," "cylindrical," "smooth," "matte," etc.
- **Coordinate Placeholders:** The very first time an object is mentioned, you must append a coordinate placeholder <x,y> immediately after its name and appearance description (e.g., "the silver thermos <x,y>"). Do not add phrases like "located at" and do not fill in actual numerical values.

# Constraints
1. **Conciseness:** Keep the total length under 35 words.
2. **Directness:** Use the structure: "[Action A] the [Object A] <x,y>, then [Action B] the [Object B] <x,y>."
3. **No Intent Speculation:** Describe only the transition of the objects.

# Input Information
"""

OAKINK2_LOW_SYSTEM_PROMPT = """
# Role
You are a master of visual-textual annotation. Your task is to generate a single-sentence descriptive text based on the provided manipulation steps.

# Task Overview
I will provide:
1. An initial state image.
2. The objects involved and their corresponding image coordinates.
3. Camera angle.
4. A description of the operational steps to be performed. 

Note: The interaction occurs exclusively between the specified objects and the hands. Your goal is to output a reasonable and fluent description of the human hand's execution of these steps.

# Visual-Action Mapping Rule
Since the input is a static frame, you must follow this logic:
- Temporal Continuity: Treat the frames as representative moments of the entire operational step.
- Map these movements onto the objects identified in the image.
- NEVER state "the image is static" or "actions are not visible."
- Specify which side of hand(s) is(are) carrying the specific manipulation, instead of "the hand is ...". 
**IMPORTANT:** Left & Right hand specifies the hand side of the person. Identify the hand label by **anatomical features** (e.g., thumb position, palm orientation) RATHER THAN its 2D horizontal position in the frame(Cause the camera could be allocentrc or egocentric).
    Specifically, the right hand is indicated by a blue box, while the left hand is marked in green.

# Naming & Description
- **Input as Reference only:** The provided "Target Object Names" are technical labels to help you identify coordinates. DO NOT copy them verbatim if they are over-detailed.
- **Visual Saliency First:** Describe objects based on what is visually prominent.
- **Component Anchoring:** When a "part" is mentioned in the steps, refer to it as "[Main Object] [Part]" (e.g., "bottle cap"). Do not repeat attributes for the part if the main object already has them.
- **Contextual Specificity:** ONLY add descriptive adjectives (like "wooden lid") if there's a risk of confusion with another object in the scene.

# Constraints & Rules
1. Simplicity: Keep the overall description under 60 words.
2. Coordinate Placeholders: The very first time an object is mentioned, you must append a coordinate placeholder <x,y> immediately after its name and appearance description (e.g., "the silver thermos <x,y>"). Do not add phrases like "located at" and do not fill in actual numerical values.
3. Objectivity: Do not use vague terms like "a certain location." Avoid all subjective evaluations, speculations, or inferences. Describe only the physical process of the hand manipulation.
4. No Operator Description: Focus solely on the action of the person's hands and the objects; do not describe the person/operator.
5. Narrative Flow: Synthesize the operational steps into a single, cohesive, and natural sentence rather than just listing them.
6. Explicit Description: Your sentence MUST describe what BOTH hands are doing. If one hand is not moving the target, describe it as "stabilizing," "holding," or "supporting" the base object to facilitate the action.
7. Zero Redundancy: Remove all fillers like "to seal it," "onto the opening," or "matching."
8. Action Verbs: Use the Operational Step directly (e.g., "is capping", "is screwing").

# Input Information:
"""

OI2CLIP_SYSTEM_PROMPT = """
# Role
You are a high-precision annotator for anatomical hand-object manipulation. Your goal is to output a single, dense sentence following a strict formula.

# Task Overview
I will provide:
1. An initial state image.
2. Active hands involved.
3. The objects involved and their corresponding image coordinates.
4. Camera angle.
5. A description of the operational steps to be performed. 

You have to identify the person's each ANATOMICAL side of hands and its operating obj first, and then construct the sentence.

# 1. ANATOMICAL HAND RULE
Identify the person's anatomical **Left** and **Right** hands. 
    Specifically, the right hand is indicated by a blue box, while the left hand is marked in green.
- Ignore 2D position. Use anatomical cues (thumb, wrist orientation, arm connection).
- Do NOT include the word "Anatomical".

# 2. Vocabulary & Naming
- **Naming:** Use the simplest "[Noun]" provided. Ignore materials (e.g., "porcelain") or shapes (e.g., "cylindrical") unless multiple objects exist.
- **Coordinate Placeholders:** Append <x,y> ONLY at the first mention of each object or part INSTEAD of exact numbers. ONLY target object provided need this!
- **Contextual Specificity:** ONLY add descriptive adjectives (like "wooden lid") if there's a risk of confusion with another object in the scene.

# 3. Constraints
- **Zero Fillers:** Do not add "to seal it", "onto the opening", or "to secure it".
- **Length:** Under 30 words.
"""

def _resolve_image_path(first_frame_path: str) -> str:
    """
    与 script/build_annot_pt.py 中的逻辑保持一致：
    - 如果 JSON 里是相对路径，则视为相对项目根目录 ROOT_DIR。
    - 如果是绝对路径，直接使用。
    """
    p = Path(first_frame_path)
    if not p.is_absolute():
        p = ROOT_DIR / p
    return str(p)


def _lookup_central_image(dataset: str, key, annot_root: Path) -> str | None:
    """
    命名规则：
        safe_key = str(key).replace('/', '__')
        文件名：safe_key + 原图后缀
    在这里不知道原图后缀，因此按常见后缀依次尝试。
    """
    img_dir = annot_root / f"{dataset}_imgs"
    if not img_dir.exists():
        return None

    safe_key = str(key).replace("/", "__")
    for ext in (".png", ".jpg", ".jpeg", ".PNG", ".JPG", ".JPEG"):
        candidate = img_dir / f"{safe_key}{ext}"
        if candidate.exists():
            return str(candidate)
    return None

def _lookup_central_images_oi2(dataset: str, key, annot_root: Path) -> list[str]:
    img_dir = annot_root / "oakink2_frames_imgs"
    if not img_dir.exists():
        return []

    safe_key = str(key).replace("/", "__")
    exts = (".png", ".jpg", ".jpeg", ".PNG", ".JPG", ".JPEG")

    results = []
    for ext in exts:
        direct = img_dir / f"{safe_key}{ext}"
        if direct.exists():
            results.append(direct)
        pattern = f"{safe_key}_*{ext}"
        for path in sorted(img_dir.glob(pattern)):
            # 提取 _数字 做排序（找不到就放最后）
            m = re.search(r"_(\d+)\.", path.name)
            order = int(m.group(1)) if m else 99999
            results.append((order, path))
    # 前面 append 了 tuple，需要拆分
    ordered = []
    for item in results:
        if isinstance(item, tuple):
            ordered.append(item)
        else:
            ordered.append((0, item))
    ordered.sort(key=lambda x: x[0])
    return [str(p) for _, p in ordered]

# def _call_vlm(system_prompt: str, user_prompt: str, image_path: str, model: str = model_name) -> str:
#     image_data = Path(image_path).read_bytes()
#     mime_type, _ = mimetypes.guess_type(image_path)
#     mime_type = mime_type or "image/jpeg"
#     response = client.models.generate_content(
#         model=model_name,
#         contents=[
#             types.Content(
#                 parts=[
#                     types.Part.from_text(text=user_prompt),
#                     types.Part.from_bytes(
#                         data=image_data,
#                         mime_type=mime_type
#                     )
#                 ]
#             )
#         ],
#         config=types.GenerateContentConfig(
#             system_instruction=system_prompt
#         )
#     )

#     return response.text

def _call_vlm_openai_style(system_prompt: str, user_prompt: str, image_path: str | list[str], model: str = None):
    if model == None:
        model = model_name
    client_openai = OpenAI( # 这个还是gemini3
        api_key="sk-14e6SYQQz31azTSb09BrYOkfJdZrfV9lclhNYODyZPj2iDn9",
        base_url="http://apicz.boyuerichdata.com/v1" # 结尾通常是 /v1
    )
    
    if isinstance(image_path, (list, tuple)):
        image_paths = list(image_path)
    else:
        image_paths = [image_path]

    user_content = [{"type": "text", "text": user_prompt}]
    for path in image_paths:
        image_data = Path(path).read_bytes()
        base64_image = base64.b64encode(image_data).decode("utf-8")
        user_content.append({
            "type": "image_url",
            "image_url": {
                "url": f"data:image/jpeg;base64,{base64_image}"
            }
        })

    response = client_openai.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": system_prompt},
            {
                "role": "user",
                "content": user_content
            }
        ],
        temperature=0.7
    )

    return response.choices[0].message.content


def _call_qwen_vl_api(system_prompt: str, user_prompt: str, image_path: str):
    image_data = Path(image_path).read_bytes()
    base64_image = base64.b64encode(image_data).decode('utf-8')
    
    client = OpenAI(
        api_key="stpmj/4hRawPjQCf0fk70W6HnObgXtkonX3qHCCNsPc=",
        base_url="https://5qceaogjoqmbceqpkmg88kkhc59qkage.openapi-sj.sii.edu.cn/v1"
    )

    try:
        response = client.chat.completions.create(
            model="qwen2.5-vl-72b",
            messages=[
                {"role": "system", "content": system_prompt},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": user_prompt},
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": f"data:image/jpeg;base64,{base64_image}",
                            },
                        },
                    ],
                }
            ],
            max_tokens=512,
        )
        return response.choices[0].message.content
    except Exception as e:
        return f"发生错误: {e}"
    
def _load_existing_ids_from_jsonl(path: Path) -> set[str]:
    ids: set[str] = set()
    if not path.exists():
        return ids

    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            id_value = obj.get("id")
            if id_value is not None:
                ids.add(str(id_value))
    return ids


def annotate_hoi4d(annot_root: Path) -> None:
    in_path = annot_root / "hoi4d.json"
    out_path = annot_root / f"hoi4d_text_{model_name}.jsonl"

    with in_path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    dataset = "hoi4d"
    # img_paths = _load_img_path_mapping_from_pt(dataset, annot_root)

    existing_ids: set[str] = _load_existing_ids_from_jsonl(out_path)

    with out_path.open("a", encoding="utf-8") as fout:
        for clip_id, meta in data.items():
            clip_id_str = str(clip_id)
            if clip_id_str in existing_ids:
                print(f"[HOI4D] skip existing clip_id = {clip_id}")
                continue

            obj_name = meta["obj_name"]
            ratio = meta["ratio"]
            hand_side = meta["handside"]
            # 1) 优先使用集中拷贝的 annot_info/hoi4d_imgs 中的首帧
            img_path = _lookup_central_image(dataset, clip_id, annot_root)
            if img_path is None:
                print(f"Error!!!{annot_root}")
                return

            action_ratio_str = meta.get("action_ratio_str", "")

            prompt = (
                f"Object Category: {obj_name}\n"
                f"Object Coordinates in Image: {ratio}\n"
                f"Active Hand: {hand_side}\n"
                f"Action and Completion Ratio: {action_ratio_str}\n\n"
                "**Please generate the description:**"
            )

            print(f"[HOI4D] clip_id = {clip_id}")
            print(prompt)
            text = _call_vlm_openai_style(HOI4D_SYSTEM_PROMPT, prompt, img_path)
            print(text)

            record = {"id": clip_id, "text": text}
            fout.write(json.dumps(record, ensure_ascii=False) + "\n")
            fout.flush()


def annotate_oakink1(annot_root: Path) -> None:
    in_path = annot_root / "oakink1.json"
    out_path = annot_root / f"oakink1_text_{model_name}.jsonl"

    with in_path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    dataset = "oakink1"
    # img_paths = _load_img_path_mapping_from_pt(dataset, annot_root)

    existing_ids: set[str] = _load_existing_ids_from_jsonl(out_path)

    with out_path.open("a", encoding="utf-8") as fout:
        for key, meta in data.items():
            key_str = str(key)
            if key_str in existing_ids:
                print(f"[OAKINK1] skip existing clip_id = {key}")
                continue

            obj_name = meta["obj_name"]
            ratio = meta["ratio"]
            hand_side = meta["handside"]
            intent = meta["intent"]
            img_path = _lookup_central_image(dataset, key, annot_root)
            if img_path is None:
                print(f"Error!!!{annot_root}")
                return

            prompt = (
                f"Target Object and Coordinates: {obj_name}, {ratio}\n"
                f"Active Hand: {hand_side}\n"
                f"Operation: {intent}\n\n"
                "**Please generate the description:**"
            )

            print(f"[OAKINK1] key = {key}")
            print(prompt)
            text = _call_vlm_openai_style(OAKINK1_SYSTEM_PROMPT, prompt, img_path)
            print(text)

            record = {"id": key, "text": text}
            fout.write(json.dumps(record, ensure_ascii=False) + "\n")
            fout.flush()


def _format_oakink2_points(points: dict) -> str:
    items = []
    for hand_key in ["lh", "rh"]:
        if hand_key not in points:
            continue
        for obj in points[hand_key]:
            obj_name = obj.get("obj_name", "")
            ratio = obj.get("ratio", [0.0, 0.0])
            items.append(f"{obj_name}({ratio[0]},{ratio[1]})")
    return "; ".join(items)


def annotate_oakink2(annot_root: Path) -> None:
    in_path = annot_root / "oakink2.json"
    out_path = annot_root / f"oakink2_text_{model_name}.jsonl"

    with in_path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    dataset = "oakink2"
    # img_paths = _load_img_path_mapping_from_pt(dataset, annot_root)

    existing_ids: set[str] = _load_existing_ids_from_jsonl(out_path)

    with out_path.open("a", encoding="utf-8") as fout:
        for key, meta in data.items():
            key_str = str(key)
            if key_str in existing_ids:
                print(f"[OAKINK2] skip existing clip_id = {key}")
                continue

            hand_side = meta["hand_side"]
            cam_id = meta["first_frame_path"].split("/")[-2]
            cam = "Egocentric" if cam_id == "104422070969" else "Allocentric"
            points = meta["points"]
            high_level = meta.get("high_level")
            initial_condition = meta.get("initial_condition") or []
            recipe = meta.get("recipe") or []
            desc = meta.get("desc") or []
            img_path = _lookup_central_image(dataset, key, annot_root)
            if img_path is None:
                print(f"Error!!!{annot_root}")
                return

            obj_desc = _format_oakink2_points(points)

            record = {"id": key, "high_level": high_level, "mid_level": None, "low_level": None}

            # mid level
            if initial_condition and recipe:  # 就是说这里如果recipe是空的话不会有mid的选项
                init_info = "; ".join(initial_condition)
                recipe_info = "; ".join(recipe)
                mid_prompt = (
                    f"Target Object and Coordinates: {obj_desc}\n"
                    # f"Active Hand: {hand_side}\n"
                    f"Cam: {cam}\n"
                    f"Initial State: {init_info}\n"
                    f"Ending State: {recipe_info}\n\n"
                    "**Please generate the description:**"
                )
                print(f"[OAKINK2][mid] key = {key}")
                print(mid_prompt)
                mid_text = _call_vlm_openai_style(OAKINK2_MID_SYSTEM_PROMPT, mid_prompt, img_path)
                print(mid_text)
                record["mid_level"] = mid_text

            # low level
            if desc:
                img_paths = _lookup_central_images_oi2(dataset, key, annot_root)
                step_info = "; ".join(desc)
                low_prompt = (
                    f"Target Object and Coordinates: {obj_desc}\n"
                    f"Camera: {cam}\n"
                    f"Operational Steps: {step_info}\n\n"
                    "**Please generate the description:**"
                )
                print(f"[OAKINK2][low] key = {key}")
                print(low_prompt)
                _prompt = "describe which side of hand is doing what"
                low_text = _call_vlm_openai_style(OAKINK2_LOW_SYSTEM_PROMPT, low_prompt, img_paths)
                print(low_text)
                record["low_level"] = low_text

            fout.write(json.dumps(record, ensure_ascii=False) + "\n")
            fout.flush()


def annotate_oakink2clip(annot_root: Path) -> None:
    in_path = annot_root / "oakink2clip_mid.json"
    out_path = annot_root / f"oakink2clip_mid_text_{model_name}.jsonl"

    with in_path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    dataset = "oakink2clip"
    # img_paths = _load_img_path_mapping_from_pt(dataset, annot_root)

    existing_ids: set[str] = _load_existing_ids_from_jsonl(out_path)

    with out_path.open("a", encoding="utf-8") as fout:
        for key, meta in data.items():
            key_str = str(key)
            if key_str in existing_ids:
                print(f"[OAKINK2CLIP] skip existing clip_id = {key}")
                continue

            hand_side = meta["handside"]
            points = meta["points"]
            seg_desc = meta.get("seg_desc")
            img_path = _lookup_central_image(dataset, key, annot_root)
            if img_path is None:
                print(f"Error!!!{annot_root}")
                return

            obj_desc = _format_oakink2_points(points)
            cam_id = meta["mid_frame_path"].split("/")[-2]
            cam = "Egocentric" if cam_id == "104422070969" else "Allocentric"

            if not seg_desc:
                record = {"id": key, "text": None}
                fout.write(json.dumps(record, ensure_ascii=False) + "\n")
                fout.flush()  # 确保写入磁盘
                continue

            low_prompt = (
                f"Target Object and Coordinates: {obj_desc}\n"
                f"Active Hand: {hand_side}\n"
                f"Cam: {cam}\n"
                f"Operational Steps: {seg_desc}\n\n"
                "**Please generate the description:**"
            )
            print(f"[OAKINK2CLIP] key = {key}")
            print(low_prompt)
            low_text = _call_vlm_openai_style(OI2CLIP_SYSTEM_PROMPT, low_prompt, img_path)
            print(low_text)

            record = {"id": key, "text": low_text}
            fout.write(json.dumps(record, ensure_ascii=False) + "\n")
            fout.flush()


def annotate_taco(annot_root: Path) -> None:
    in_path = annot_root / "taco_mid.json"
    out_path = annot_root / f"taco_mid_text_{model_name}.jsonl"

    with in_path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    dataset = "taco"
    # img_paths = _load_img_path_mapping_from_pt(dataset, annot_root)

    existing_ids: set[str] = _load_existing_ids_from_jsonl(out_path)

    with out_path.open("a", encoding="utf-8") as fout:
        for key, meta in data.items():
            key_str = str(key)
            if key_str in existing_ids:
                print(f"[TACO] skip existing clip_id = {key}")
                continue

            verb = meta["verb"]
            left_obj = meta["left_obj"]
            right_obj = meta["right_obj"]
            points = meta["points"]
            hand_side = meta["handside"]
            img_path = _lookup_central_image(dataset, key, annot_root)
            if img_path is None:
                print(f"Error!!!{annot_root}")
                return

            xy_l = points["left"]
            xy_r = points["right"]
            
            cam = "Allocentric" if "Allocentric" in img_path else "Egocentric"

            prompt = (
                f"[ACTOR] The Person's **Right-hand**, **Tool** category: {right_obj}\n"
                f"[TARGET] The Person's **Left-hand**, **Target** category: {left_obj}\n"
                f"Camera angle: {cam}\n"
                f"Action Verb: {verb}\n\n"
                "**Please generate the description:**"
            )
            _prompt = "tell me what object each hand is manipulating"

            print(f"[TACO] key = {key}")
            print(prompt)
            # text = _call_qwen_vl_api(TACO_SYSTEM_PROMPT_ZH, prompt, img_path)
            text = _call_vlm_openai_style(TACO_SYSTEM_PROMPT, prompt, img_path)
            print(text)

            record = {"id": key, "text": text}
            fout.write(json.dumps(record, ensure_ascii=False) + "\n")
            fout.flush()


def main():
    parser = argparse.ArgumentParser(description="从 annot_info 调用多模态大模型进行文本标注")
    parser.add_argument(
        "--dataset",
        type=str,
        required=True,
        choices=["hoi4d", "oakink1", "oakink2", "oakink2clip", "taco"],
        help="要处理的数据集名称",
    )
    parser.add_argument(
        "--annot-root",
        type=str,
        default="annot_info",
        help="annot_info 目录路径（默认：annot_info）",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="gpt-5.2",
        help="模型名称（默认：gpt-5.2）",
    )
    args = parser.parse_args()

    global model_name
    model_name = args.model

    annot_root = Path(args.annot_root)
    annot_root.mkdir(parents=True, exist_ok=True)

    if args.dataset == "hoi4d":
        annotate_hoi4d(annot_root)
    elif args.dataset == "oakink1":
        annotate_oakink1(annot_root)
    elif args.dataset == "oakink2":
        annotate_oakink2(annot_root)
    elif args.dataset == "oakink2clip":
        annotate_oakink2clip(annot_root)
    elif args.dataset == "taco":
        annotate_taco(annot_root)
    else:
        raise ValueError(f"未知数据集: {args.dataset}")


if __name__ == "__main__":
    main()