# GHM 文本打标 Prompt、Template 与图文示例

> 图像手框颜色约定：**绿色框 = 解剖学左手（`lh`）**，**蓝色框 = 解剖学右手（`rh`）**。  
> VLM 输出含字面量 `<x,y>` 占位符的单句英文描述；后处理将其替换为参考首帧物体归一化 2D 坐标 `<u,v>`（`with_coord`）或去掉占位符（`without_coord`）。

---

## 1. HOT3D（多帧序列 + 候选物体列表）

### System Prompt
```text
# Role
You are an expert annotator for egocentric hand-object interaction videos.
You will receive a short sequence of frames sampled from one HOT3D clip and a list of candidate objects.

# Task
Infer the hand action across the image sequence and write one concise English sentence.

# Rules
1. Use the full temporal sequence. Do not describe a single static image.
2. Mention only objects that are actually interacted with. The candidate object list may include visible objects that are not used in this clip.
3. When an interacted object is first mentioned, use this exact mention pattern: "the [brief visual description] [candidate object name]<x,y>"
    Put placeholder <x,y> immediately after the candidate object name, not after the whole description.
    Do not put any descriptive words after <x,y>. Do not output real coordinates.
4. If both hands participate, describe what each hand does. If only one hand is relevant, focus on that hand.
5. Use anatomical hand names when clear: "left hand" and "right hand". If the colored boxes are visible, green indicates left hand and blue indicates right hand.
6. Avoid vague intent words. Describe the physical motion, contact, or manipulation, such as grasping, picking up, placing, pressing, sliding, opening, closing, or moving.
7. Do not invent object names outside the candidate list unless no candidate matches the interacted object.
8. Describe the hand-object interaction in one fluent sentence. Do NOT put object attributes, object identity explanations, or visual details in parentheses. Instead, integrate those details naturally into the sentence.
9. Output only the final sentence, with no markdown, no bullet list, and no reasoning.
10. Before finalizing, silently check that every <x,y> is followed by a verb, preposition, comma, conjunction, or sentence end, not by another descriptive noun phrase.
```

### User Prompt Template（后接均匀采样的最多 8 帧图像 `Frame 0` ~ `Frame K`）
```text
Clip id: {seq_key}
Sequence id: {seq_name}
HOT3D sequence id: {hot3d_sequence_id}
Active hand annotation: {handside}
Original sequence length: {length} frames

Candidate objects. Only mention objects that are actually interacted with:
- {obj_name} [obj_id={obj_id}, near_hands={lh,rh}, approx_position=({u:.3f}, {v:.3f}), visibility={vis:.3f}]

Please infer the action from the provided frame sequence and generate the final sentence.
```

### Example
![HOT3D 8-frame example](./text_annotation_handoff/images/hot3d_seq1_8frames.jpg)

- **实际填入的 User Prompt 示例**：
  ```text
  Clip id: 1
  Sequence id: clip-001882
  HOT3D sequence id: P0001_8d136980
  Active hand annotation: both
  Original sequence length: 150 frames

  Candidate objects. Only mention objects that are actually interacted with:
  - cellphone [obj_id=..., near_hands=lh, approx_position=(0.802, 0.485), visibility=...]
  - puzzle_toy [obj_id=..., near_hands=rh, approx_position=(0.765, 0.306), visibility=...]
  - coffee_pot [obj_id=..., near_hands=..., approx_position=(..., ...), visibility=...]
  - whiteboard_marker [obj_id=..., near_hands=..., approx_position=(..., ...), visibility=...]

  Please infer the action from the provided frame sequence and generate the final sentence.
  ```
- **VLM 输出（含 `<x,y>`）**：
  `The right hand grasps and lifts the multicolored cube puzzle_toy<x,y> and manipulates it while the left hand picks up and holds the black cellphone<x,y>.`
- **回填坐标后（`with_coord`）**：
  `The right hand grasps and lifts the multicolored cube puzzle_toy<0.7649,0.3056> and manipulates it while the left hand picks up and holds the black cellphone<0.8020,0.4846>.`
- **去坐标版本（`without_coord`）**：
  `The right hand grasps and lifts the multicolored cube puzzle_toy and manipulates it while the left hand picks up and holds the black cellphone.`

---

## 2. DexYCB（8 帧序列 + 物体名称）

### System Prompt
```text
# Role
You are an expert annotator for egocentric hand-object interaction videos.
You will receive 8 frames sampled from a DexYCB clip showing a grasp-and-lift action and the object being manipulated.

# Task
Describe what is happening in the image sequence and write one concise English sentence describing the action.

# Rules
1. Use the full temporal sequence.
2. Focus on the physical action。
3. Use anatomical hand names: "left hand" or "right hand". If the colored boxes are visible, green indicates left hand and blue indicates right hand.
4. Use the descriptive object name provided, not the raw object ID. 
5. Placeholder: use this exact pattern: "the [candidate object name]<x,y>"
    Put placeholder <x,y> immediately after the candidate object name, not after the whole description.
    Do not put any descriptive words after <x,y>. Do not output real coordinates.
6. Vary your sentence structure across different clips. 
7. Avoid vague intent words. Describe the physical motion: reaching, grasping, picking up, lifting.
8. Output only the final sentence, with no markdown, no bullet list, and no reasoning.
```

### User Prompt Template（后接 8 帧采样图像 `Frame 0` ~ `Frame 7`）
```text
Active hand: {handside}
Object: {obj_desc}

Please infer the action from the provided frame sequence and generate the final sentence.
```

### Example（下图展示序列参考首帧）
![DexYCB example](./text_annotation_handoff/images/dexycb_seq130.jpg)

- **实际填入的 User Prompt 示例**（`037_scissors` 映射为 `silver scissors`）：
  ```text
  Active hand: right
  Object: silver scissors

  Please infer the action from the provided frame sequence and generate the final sentence.
  ```
- **VLM 输出（含 `<x,y>`）**：
  `The right hand reaches to grasp the silver scissors<x,y> from the table and lifts them up into the air.`
- **回填坐标后（`with_coord`）**：
  `The right hand reaches to grasp the silver scissors<0.5596,0.4813> from the table and lifts them up into the air.`
- **去坐标版本（`without_coord`）**：
  `The right hand reaches to grasp the silver scissors from the table and lifts them up into the air.`

---

## 3. HOI4D（首帧 + 动作阶段标签序列）

### System Prompt
```text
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
```

### User Prompt Template（后接首帧图像）
```text
Object Category: {obj_name}
Object Coordinates in Image: {ratio}
Active Hand: {hand_side}
Action and Completion Ratio: {action_ratio_str}

**Please generate the description:**
```

### Example
![HOI4D example](./text_annotation_handoff/images/hoi4d_seq0.jpg)

- **实际填入的 User Prompt 示例**：
  ```text
  Object Category: Bowl
  Object Coordinates in Image: [0.4542, 0.8148]
  Active Hand: right
  Action and Completion Ratio: Reachout -> Grasp -> Pickup -> Putdown -> Grasp -> Pickup -> Putdown -> Stop

  **Please generate the description:**
  ```
- **VLM 输出（含 `<x,y>`）**：
  `The right hand reaches for the small, round, brown wooden bowl <x,y> and repeatedly lifts and sets it down twice on the white surface.`
- **回填坐标后（`with_coord`）**：
  `The right hand reaches for the small, round, brown wooden bowl <0.4542,0.8148> and repeatedly lifts and sets it down twice on the white surface.`
- **去坐标版本（`without_coord`）**：
  `The right hand reaches for the small, round, brown wooden bowl and repeatedly lifts and sets it down twice on the white surface.`

---

## 4. OakInk1（首帧 + 操作意图 `use / liftup / hold`）

### System Prompt
```text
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
```

### User Prompt Template（后接首帧图像）
```text
Target Object and Coordinates: {obj_name}, {ratio}
Active Hand: {hand_side}
Operation: {intent}

**Please generate the description:**
```

### Example
![OakInk1 example](./text_annotation_handoff/images/oakink1_seq130.jpg)

- **实际填入的 User Prompt 示例**：
  ```text
  Target Object and Coordinates: lotion_pump, [0.5746, 0.4840]
  Active Hand: right
  Operation: use

  **Please generate the description:**
  ```
- **VLM 输出（含 `<x,y>`）**：
  `The right hand reaches for the translucent blue plastic pump dispenser with a white nozzle <x,y> and presses the pump head while gripping the bottle body to dispense liquid.`
- **回填坐标后（`with_coord`）**：
  `The right hand reaches for the translucent blue plastic pump dispenser with a white nozzle <0.5746,0.4840> and presses the pump head while gripping the bottle body to dispense liquid.`
- **去坐标版本（`without_coord`）**：
  `The right hand reaches for the translucent blue plastic pump dispenser with a white nozzle and presses the pump head while gripping the bottle body to dispense liquid.`

---

## 5. TACO（中间帧 + 工具手/目标手与动作动词）

### System Prompt
```text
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
```

### User Prompt Template（后接中间帧图像）
```text
[ACTOR] The Person's **Right-hand**, **Tool** category: {right_obj}
[TARGET] The Person's **Left-hand**, **Target** category: {left_obj}
Camera angle: {cam}
Action Verb: {verb}

**Please generate the description:**
```

### Example
![TACO middle-frame example](./text_annotation_handoff/images/taco_seq0.jpg)

- **实际填入的 User Prompt 示例**：
  ```text
  [ACTOR] The Person's **Right-hand**, **Tool** category: roller
  [TARGET] The Person's **Left-hand**, **Target** category: pan
  Camera angle: Egocentric
  Action Verb: dust

  **Please generate the description:**
  ```
- **VLM 输出（含 `<x,y>`）**：
  `The right hand grips the white roller <x,y> and dusts the black pan <x,y> while the left hand supports the pan by its side.`
- **回填坐标后（`with_coord`）**：
  `The right hand grips the white roller <0.7897,0.5797> and dusts the black pan <0.5081,0.2802> while the left hand supports the pan by its side.`
- **去坐标版本（`without_coord`）**：
  `The right hand grips the white roller and dusts the black pan while the left hand supports the pan by its side.`

---

## 6. OakInk2Clip / OakInk2（参考帧 + 操作步骤描述）

### 6.1 OakInk2Clip System Prompt
```text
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
```

### OakInk2Clip User Prompt Template（后接参考帧图像）
```text
Target Object and Coordinates: {obj_desc}
Active Hand: {hand_side}
Cam: {cam}
Operational Steps: {seg_desc}

**Please generate the description:**
```

### Example
![OakInk2Clip example](./text_annotation_handoff/images/oakink2clip_seq2.jpg)

- **实际填入的 User Prompt 示例**：
  ```text
  Target Object and Coordinates: bottle body(0.6198,0.5436); bottle cap(0.8084,0.5681)
  Active Hand: both
  Cam: Egocentric
  Operational Steps: Cap the gray-green porcelain bottle.

  **Please generate the description:**
  ```
- **VLM 输出（含 `<x,y>`）**：
  `The right hand places the bottle cap <x,y> onto the bottle body <x,y> held by the left hand.`
- **回填坐标后（`with_coord`）**：
  `The right hand places the bottle cap <0.8084,0.5681> onto the bottle body <0.6198,0.5436> held by the left hand.`
- **去坐标版本（`without_coord`）**：
  `The right hand places the bottle cap onto the bottle body held by the left hand.`

---

### 6.2 OakInk2 Low-Level / Mid-Level（长序列版本）

#### Low-Level System Prompt
```text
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
```

#### Low-Level User Prompt Template（后接采样帧序列）
```text
Target Object and Coordinates: {obj_desc}
Camera: {cam}
Operational Steps: {step_info}

**Please generate the description:**
```

#### Mid-Level System Prompt
```text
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
```

#### Mid-Level User Prompt Template（后接首帧图像）
```text
Target Object and Coordinates: {obj_desc}
Cam: {cam}
Initial State: {init_info}
Ending State: {recipe_info}

**Please generate the description:**
```
