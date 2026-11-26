"""Copy into an existing Pipecat Agent after installing voicebase-local[pipecat].

The transport must output 16 kHz mono audio. VoiceBase includes STT, so do not
add a second ungated STT service in parallel with it.
"""
from pipecat.pipeline.pipeline import Pipeline

from voicebase import SessionConfig, VoiceSDK
from voicebase.integrations.pipecat import VoiceBaseProcessor


def build_pipeline(transport_input, llm_context_aggregator, llm, tts, transport_output):
    sdk = VoiceSDK()
    sdk.load_models()
    voice = VoiceBaseProcessor(sdk, SessionConfig(application_id="pipecat-demo"))
    return sdk, Pipeline([transport_input, voice, llm_context_aggregator, llm, tts, transport_output])


# The app owns SDK lifetime: call sdk.close() after the pipeline ends.
# Listen for VoiceBaseFrame to show observations and use sdk.resolve_context(event)
# only for the final current event. Never insert unconfirmed candidate preferences.
