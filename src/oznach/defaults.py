"""Default pipeline and tag vocabulary.

These are only seeds: everything is copied into the database on first run and
can be edited from the CLI, the API or the web UI afterwards.
"""

from __future__ import annotations

from .schemas import (
    ImageCaptionStep,
    Pipeline,
    SceneDetection,
    TagStep,
    VideoCaptionStep,
)

# Many local models (Gemma 4, Qwen3, ...) emit their chain of thought as the
# message content. That burns the token budget and leaves the answer cut off.
# A system prompt plus llama.cpp's "thinking off" switch keeps output clean.
CAPTION_SYSTEM_PROMPT = (
    "You are a precise visual describer. Answer directly in plain prose. "
    "Never include your reasoning, analysis, planning, or restate the "
    "instructions. Do not use markdown headings."
)
TAG_SYSTEM_PROMPT = (
    "You are a tagging assistant. Return only JSON that matches the requested "
    "schema. Never explain, think out loud, or add commentary."
)

DEFAULT_TAG_VOCABULARY: list[tuple[str, str, str]] = [
    # (name, category, description)
    ("1girl", "subject", "one female character"),
    ("1boy", "subject", "one male character"),
    ("2girls", "subject", "two female characters"),
    ("2boys", "subject", "two male characters"),
    ("multiple_girls", "subject", "three or more female characters"),
    ("multiple_boys", "subject", "three or more male characters"),
    ("solo", "subject", "a single character in frame"),
    ("couple", "subject", "two characters in a romantic/intimate context"),
    ("group", "subject", "a group of people"),
    ("solo_focus", "composition", "one character dominates the frame"),
    ("close_up", "composition", "face or body fills the frame"),
    ("full_body", "composition", "the whole body is visible"),
    ("upper_body", "composition", "from the waist up"),
    ("from_above", "composition", "camera looks down at the subject"),
    ("from_below", "composition", "camera looks up at the subject"),
    ("from_side", "composition", "side view"),
    ("from_behind", "composition", "view from behind"),
    ("pov", "composition", "point of view shot"),
    ("wide_shot", "composition", "wide framing with lots of environment"),
    ("portrait", "composition", "portrait framing"),
    ("indoors", "setting", "inside a building"),
    ("outdoors", "setting", "outside"),
    ("bedroom", "setting", "bedroom"),
    ("bathroom", "setting", "bathroom"),
    ("kitchen", "setting", "kitchen"),
    ("living_room", "setting", "living room"),
    ("office", "setting", "office"),
    ("classroom", "setting", "classroom"),
    ("hotel_room", "setting", "hotel room"),
    ("shower", "setting", "shower"),
    ("bathtub", "setting", "bathtub"),
    ("pool", "setting", "swimming pool"),
    ("beach", "setting", "beach"),
    ("forest", "setting", "forest"),
    ("street", "setting", "street"),
    ("car", "setting", "inside a car"),
    ("bed", "setting", "on a bed"),
    ("couch", "setting", "on a couch"),
    ("floor", "setting", "on the floor"),
    ("mirror", "setting", "mirror in the scene"),
    ("window", "setting", "window in the scene"),
    ("day", "lighting", "daytime"),
    ("night", "lighting", "night time"),
    ("sunset", "lighting", "sunset lighting"),
    ("dark", "lighting", "low light / dark scene"),
    ("bright", "lighting", "brightly lit"),
    ("neon", "lighting", "neon lighting"),
    ("candlelight", "lighting", "lit by candles"),
    ("natural_light", "lighting", "natural lighting"),
    ("nude", "clothing", "no clothing"),
    ("topless", "clothing", "bare chest"),
    ("bottomless", "clothing", "no lower garments"),
    ("underwear", "clothing", "underwear"),
    ("lingerie", "clothing", "lingerie"),
    ("swimsuit", "clothing", "swimsuit / bikini"),
    ("dress", "clothing", "dress"),
    ("skirt", "clothing", "skirt"),
    ("jeans", "clothing", "jeans"),
    ("shirt", "clothing", "shirt"),
    ("uniform", "clothing", "uniform"),
    ("red_hair", "appearance", "red hair"),
    ("blonde_hair", "appearance", "blonde hair"),
    ("black_hair", "appearance", "black hair"),
    ("brown_hair", "appearance", "brown hair"),
    ("white_hair", "appearance", "white hair"),
    ("long_hair", "appearance", "long hair"),
    ("short_hair", "appearance", "short hair"),
    ("ponytail", "appearance", "hair tied in a ponytail"),
    ("tattoo", "appearance", "visible tattoo"),
    ("glasses", "appearance", "wearing glasses"),
    ("smile", "expression", "smiling"),
    ("serious", "expression", "serious expression"),
    ("looking_at_viewer", "expression", "looking at the camera"),
    ("closed_eyes", "expression", "eyes closed"),
    ("kissing", "action", "kissing"),
    ("hugging", "action", "hugging"),
    ("standing", "action", "standing"),
    ("sitting", "action", "sitting"),
    ("lying", "action", "lying down"),
    ("kneeling", "action", "kneeling"),
    ("walking", "action", "walking"),
    ("dancing", "action", "dancing"),
    ("talking", "action", "talking / speaking"),
    ("undressing", "action", "taking off clothes"),
    ("sex", "action", "explicit sexual activity"),
    ("oral", "action", "oral sexual activity"),
    ("masturbation", "action", "masturbation"),
    ("handjob", "action", "handjob"),
    ("fingering", "action", "fingering"),
    ("penetration", "action", "penetration"),
    ("cum", "action", "visible semen"),
    ("sweat", "detail", "sweaty skin"),
    ("wet", "detail", "wet body / wet surface"),
    ("smoke", "detail", "smoke in the scene"),
    ("fire", "detail", "open fire"),
    ("toy", "detail", "sex toy"),
    ("condom", "detail", "condom"),
    ("camera", "detail", "camera visible"),
    ("phone", "detail", "phone visible"),
    ("food", "detail", "food visible"),
    ("drink", "detail", "drink visible"),
    ("animals", "detail", "animals in the scene"),
]


def default_pipeline() -> Pipeline:
    """The pipeline installed on a fresh database."""

    return Pipeline(
        name="default",
        version=3,
        system_prompt=CAPTION_SYSTEM_PROMPT,
        reply_prefix="The scene shows",
        notes=(
            "Scene-level captioning for images and videos. Image steps run on "
            "one keyframe per scene; video steps sample frames across the "
            "scene (capped by max_clip_seconds). Truncated responses are "
            "retried with a larger budget and flagged; set disable_thinking if "
            "a model dumps its reasoning into the caption. The pipeline-wide "
            "system_prompt and reply_prefix apply to every step unless a step "
            "overrides the system prompt. Edit prompts freely."
        ),
        scene_detection=SceneDetection(
            enabled=True,
            threshold=0.1,
            min_scene_seconds=1.0,
            max_scene_seconds=None,
        ),
        steps=[
            ImageCaptionStep(
                id="describe",
                name="Scene description",
                prompt=(
                    "Describe this scene in detail: the people, what they are "
                    "doing, their clothing and appearance, the setting, and the "
                    "lighting. Be concrete and factual. Do not moralise."
                ),
                temperature=0.2,
                max_tokens=768,
                frame_position=0.5,
            ),
            ImageCaptionStep(
                id="setting",
                name="Place and atmosphere",
                prompt=(
                    "Describe the place where this scene is taking place and "
                    "its atmosphere: location, room type, furniture, time of "
                    "day, lighting and mood. Do not describe the people."
                ),
                temperature=0.2,
                max_tokens=384,
                frame_position=0.5,
            ),
            ImageCaptionStep(
                id="characters",
                name="Characters",
                prompt=(
                    "Describe the characters in this scene: how many there "
                    "are, their apparent gender and age range, hair, body, "
                    "clothing, expressions and poses. Do not invent details "
                    "that are not visible."
                ),
                temperature=0.2,
                max_tokens=512,
                frame_position=0.5,
            ),
            VideoCaptionStep(
                id="video_action",
                name="Video action",
                prompt=(
                    "These frames are samples from a single video scene, in "
                    "chronological order. Describe what happens in the scene: "
                    "the action, how the people move, and how the scene "
                    "changes from the first frame to the last. Be concrete."
                ),
                temperature=0.2,
                max_tokens=768,
                max_clip_seconds=15.0,
                max_frames=4,
            ),
            TagStep(
                id="tags",
                name="Tags",
                prompt=(
                    "Pick the tags that apply to this scene from the allowed "
                    "list. Use only tags from the list. Prefer specific tags "
                    "over generic ones. Return at most {max_tags} tags.\n\n"
                    "Allowed tags:\n{tag_list}\n\n"
                    "Scene captions:\n{captions}\n\n"
                    "Return JSON only, matching the given schema."
                ),
                system_prompt=TAG_SYSTEM_PROMPT,
                temperature=0.0,
                max_tokens=256,
                max_tags=20,
                include_previous_captions=True,
                json_schema={
                    "type": "object",
                    "properties": {
                        "tags": {
                            "type": "array",
                            "items": {"type": "string"},
                            "maxItems": 20,
                        }
                    },
                    "required": ["tags"],
                    "additionalProperties": False,
                },
            ),
        ],
    )
