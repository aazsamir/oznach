# oznach

Oznach is a media captioning tool that uses AI to generate captions for images and videos (mainly NSFW content).

list of requirements:
- web ui
- distinct api server (python)
- cli tool
- user adds path to media they already have on the pc, no uploading/storage of media on the server
- videos are split into scenes, with scene detection and captioning for each scene
- different captioning methods
    - image captioning - for each scene, generate a caption for image from that scene (using image2text model)
    - video captioning - for each scene, generate a caption for the video segment (using video2text model), it also should support max length of the video segment to caption
- captioning of one scene may be done using many distinct prompts, for example
    - prompt 1: "Describe the scene in detail"
    - prompt 2: "Describe the place where the scene is taking place"
    - prompt 3: "Describe the characters in the scene"
  so it isn't just one api-call per scene, but multiple calls with different prompts
- JSON schema for output of captioning results
- there also should be a step that will extract tags for each scene, from predefined (but user modifiable) tags, like "red_hair", "night", (like danbooru tags)
- each api call is using llama.cpp chat-completions v1 api (openai compatible api)
- user can modify pipeline, by adding, changing prompts
- code must be of excellent quality, with high test coverage
- system will be used for captioning massive datasets, so long-running jobs, and some export of data is needed
