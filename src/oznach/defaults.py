"""Default pipeline and tag vocabulary.

These are only seeds: everything is copied into the database on first run and
can be edited from the CLI, the API or the web UI afterwards.
"""

from __future__ import annotations

from .schemas import (
    CombineNode,
    Edge,
    ImageNode,
    LiteralNode,
    Pipeline,
    PromptNode,
    SceneDetection,
    StoreFieldNode,
    StoreTagsNode,
    TagsNode,
    TemplateNode,
    VideoNode,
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
    """The graph installed on a fresh database.

    Four caption nodes per scene feed a template, which feeds one tag call, which
    a sink writes to the database. The media-level branch at the bottom shows
    the other half of the model: ``combine`` collapses every scene's captions
    into one block, so a single text call can title the whole video. That branch
    is wired but disabled — it costs one extra request per media item.
    """

    return Pipeline(
        name="default",
        version=4,
        system_prompt=CAPTION_SYSTEM_PROMPT,
        reply_prefix="The scene shows",
        notes=(
            "Scene-level captioning for images and videos: image nodes run on one "
            "keyframe per scene, video nodes sample frames across the scene "
            "(capped by max_clip_seconds). The template below collects the four "
            "scene captions and feeds the tag call; the disabled media branch "
            "shows how to run a node once per media item instead of per scene."
        ),
        scene_detection=SceneDetection(
            enabled=True,
            threshold=0.1,
            min_scene_seconds=1.0,
            max_scene_seconds=None,
        ),
        nodes=[
            LiteralNode(
                id="prompt_describe",
                name="Describe prompt",
                pos=(0, 0),
                text=(
                    "Describe this scene in detail: the people, what they are "
                    "doing, their clothing and appearance, the setting, and the "
                    "lighting. Be concrete and factual."
                ),
            ),
            ImageNode(
                id="describe",
                name="Scene description",
                pos=(320, 0),
                temperature=0.2,
                max_tokens=1024,
                frame_position=0.5,
            ),
            LiteralNode(
                id="prompt_setting",
                name="Setting prompt",
                pos=(0, 160),
                text=(
                    "Describe the place where this scene is taking place and its "
                    "atmosphere: location, room type, furniture, time of day, "
                    "lighting and mood. Do not describe the people."
                ),
            ),
            ImageNode(
                id="setting",
                name="Place and atmosphere",
                pos=(320, 160),
                temperature=0.2,
                max_tokens=512,
                frame_position=0.5,
            ),
            LiteralNode(
                id="prompt_characters",
                name="Characters prompt",
                pos=(0, 320),
                text=(
                    "Describe the characters in this scene: how many there are, "
                    "their apparent gender and age range, hair, body, clothing, "
                    "expressions and poses. Do not invent details that are not "
                    "visible."
                ),
            ),
            ImageNode(
                id="characters",
                name="Characters",
                pos=(320, 320),
                temperature=0.2,
                max_tokens=768,
                frame_position=0.5,
            ),
            LiteralNode(
                id="prompt_action",
                name="Action prompt",
                pos=(0, 480),
                text=(
                    "These frames are samples from a single video scene, in "
                    "chronological order. Describe what happens in the scene: the "
                    "action, how the people move, and how the scene changes from "
                    "the first frame to the last. Be concrete."
                ),
            ),
            VideoNode(
                id="video_action",
                name="Video action",
                pos=(320, 480),
                temperature=0.2,
                max_tokens=1024,
                max_clip_seconds=15.0,
                max_frames=3,
            ),
            TemplateNode(
                id="all_captions",
                name="All scene captions",
                pos=(640, 160),
                template="{a}\n\n{b}\n\n{c}\n\n{d}",
            ),
            TemplateNode(
                id="prompt_tags",
                name="Tags prompt",
                pos=(640, 480),
                template=(
                    "Pick the tags that apply to this scene from the allowed list. "
                    "Use only tags from the list. Prefer specific tags over generic "
                    "ones. Return at most {max_tags} tags.\n\n"
                    "Allowed tags:\n{tag_list}\n\n"
                    "Scene captions:\n{a}"
                ),
            ),
            TagsNode(
                id="tags",
                name="Tags",
                pos=(960, 320),
                system_prompt=TAG_SYSTEM_PROMPT,
                temperature=0.0,
                max_tokens=512,
                max_tags=20,
            ),
            StoreTagsNode(
                id="store_tags",
                name="Store tags",
                pos=(1280, 320),
                allow_new=False,
            ),
            # -- media level (disabled by default: one extra request per item) --
            CombineNode(
                id="media_captions",
                name="Every scene caption",
                pos=(0, 680),
            ),
            TemplateNode(
                id="title_prompt",
                name="Title prompt",
                pos=(320, 680),
                template=(
                    "Write a short title (at most 12 words) for this video, using "
                    "the file name and the scene captions below.\n\n"
                    "File name: {media_name}\n\n{a}"
                ),
            ),
            PromptNode(
                id="title",
                name="Media title",
                enabled=False,
                pos=(640, 680),
                temperature=0.3,
                max_tokens=128,
            ),
            StoreFieldNode(
                id="store_title",
                name="Store title",
                enabled=False,
                pos=(960, 680),
                field="title",
            ),
        ],
        edges=[
            Edge(**{"from": "prompt_describe", "to": "describe", "to_port": "prompt"}),
            Edge(**{"from": "prompt_setting", "to": "setting", "to_port": "prompt"}),
            Edge(**{"from": "prompt_characters", "to": "characters", "to_port": "prompt"}),
            Edge(**{"from": "prompt_action", "to": "video_action", "to_port": "prompt"}),
            Edge(**{"from": "describe", "to": "all_captions", "to_port": "a"}),
            Edge(**{"from": "setting", "to": "all_captions", "to_port": "b"}),
            Edge(**{"from": "characters", "to": "all_captions", "to_port": "c"}),
            Edge(**{"from": "video_action", "to": "all_captions", "to_port": "d"}),
            Edge(**{"from": "all_captions", "to": "prompt_tags", "to_port": "a"}),
            Edge(**{"from": "prompt_tags", "to": "tags", "to_port": "prompt"}),
            Edge(
                **{
                    "from": "tags",
                    "from_port": "tags",
                    "to": "store_tags",
                    "to_port": "tags",
                }
            ),
            Edge(**{"from": "all_captions", "to": "media_captions", "to_port": "items"}),
            Edge(**{"from": "media_captions", "to": "title_prompt", "to_port": "a"}),
            Edge(**{"from": "title_prompt", "to": "title", "to_port": "prompt"}),
            Edge(**{"from": "title", "to": "store_title", "to_port": "value"}),
        ],
        default_image_model=None,
        default_video_model=None,
        default_text_model=None,
    )
