# Deliver generated images through reply handles with daily quotas

Dashulya can draw images on request. The reply agent composes a visual prompt from
the request and conversation context, the provider creates the image, and Telegram
delivers it as part of the same reply batch. Image generation costs money per
attempt and runs longer than ordinary tools, so request cost and spending limits
must be enforced before the provider is called.

The reply agent calls `generate_image(prompt)` and receives only a small JSON
status. Image bytes stay in a per-turn `ImageGenerationTurn` created by
`ReplyDelivery` and passed through `Dialogue` into the agent's dependencies. A
successful result returns the handle `generated`; the model puts it into one
`Reply.image` field. `Dialogue` clears any handle that does not match the current
turn's generated image, so invented handles or handles from other turns never
reach Telegram. `ReplyDelivery` sends one photo with a rendered caption of at most
1024 UTF-16 units; longer text follows as separate ordinary messages. Photo sends
are attempted once, like text and stickers, and sent photos are captured into chat
history with their caption and reply trigger. Whisper turns never receive an
image turn, so the tool reports unavailability instead of generating. Editing and
reference-image inputs are out of scope.

Every request uses the cheapest supported profile: `quality=low`,
`complexity=low`, one image, no partial images, and the smallest square size above
the API floor (`816x816`). The prompt is capped at 1000 characters, failed calls
are not retried automatically, image bytes never return to the model, and after a
successful generation the agent finishes the turn without other tools. The client
records provider-reported output tokens in logs and on the reservation. The
existing `OPENAI_API_KEY` authenticates the direct Images API request;
`OpenAIImageGenerator` uses a bounded HTTP client without SDK-level retries.
`IMAGE_PROVIDER` selects the `domain.images.ImageGenerator` implementation. The
default `openai` provider is enabled by setting `IMAGE_MODEL`; the `compatible`
provider uses any OpenAI-compatible gateway (`COMPATIBLE_BASE_URL`,
`COMPATIBLE_API_KEY`) with its generic `size=1024x1024` profile.
`MODEL_PROVIDER=compatible` similarly moves reply, classifier and
embedding calls to the configured gateway using structured Responses API schemas
for classifiers and a transient provider-error retry. Quotas, delivery and
failure handling stay identical across providers.

Limits use calendar days in `BOT_TIMEZONE`. The configured owner is unlimited and
never recorded. Other human senders share an account allowance of two successful
generations per day across all chats and a per-chat allowance of twenty per day;
the owner's generations do not consume the chat allowance. Both limits are
configuration values. A reservation is inserted before the provider call inside
one transaction holding advisory locks on the account and then the chat, so
parallel requests cannot exceed either allowance. A provider failure or cancelled
attempt releases its reservation; rows stuck in `reserved` stop counting after the
ten-minute stale threshold. Only successful generations consume the limit, and
refusals return exact scope, limit, used and reset time values for Dashulya to
explain in character. `image_generations` stores the reservation log and output
token count.

AG2's deterministic `TealTigerMiddleware` is attached fresh per turn through
`agent.ask(middleware=...)`. A per-tool rate limit allows one `generate_image` call
per turn, duplicating the in-tool guard at the framework boundary, and the nominal
`budget_limit` of $0.05 with a $0.002 per-call estimate stops tool loops after a
bounded number of calls. Its flat per-call estimate cannot price an image
separately from other tools, so monetary image limits come from the fixed cheap
profile, one generation per turn and the daily quotas instead. Denials are logged
with reason codes.

Rejected alternatives: relying on TealTiger's flat estimate as the image budget
(not tied to real price, cumulative on the shared agent, and unscoped to one
tool); the Responses API server-side image tool (no application gate before
spending, no per-turn quota enforcement, no model or complexity choice); and
sending photos directly from the tool through a domain interface (would move
captions, reply targets and ordering into model-facing tool arguments and could
deliver an image before the reply batch forms).
