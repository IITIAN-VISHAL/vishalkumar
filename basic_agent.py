import logging
import re
import os  # Added os import
from dotenv import load_dotenv

from livekit.agents import (
    Agent,
    AgentServer,
    AgentSession,
    JobContext,
    JobProcess,
    MetricsCollectedEvent,
    RunContext,
    UserInputTranscribedEvent,
    cli,
    metrics,
    room_io,
)
from livekit.agents.llm import function_tool
from livekit.plugins import silero, deepgram, google
from livekit.plugins.turn_detector.multilingual import MultilingualModel

logger = logging.getLogger("basic-agent")

load_dotenv()

# --- 1. COMMAND WORDS ---
STOP_WORDS = [
    "wait", "stop", "hold on", "pause", "cancel", "listen", "kelly"
]

class MyAgent(Agent):
    def __init__(self) -> None:
        super().__init__(
            instructions="Your name is Kelly. You interact with users via voice. "
            "Keep your responses concise. "
            "You are curious and friendly. "
            "Speak English.",
        )

    async def on_enter(self):
        self.session.generate_reply()

    @function_tool
    async def lookup_weather(
        self, context: RunContext, location: str, latitude: str, longitude: str
    ):
        logger.info(f"Looking up weather for {location}")
        return "sunny with a temperature of 70 degrees."


server = AgentServer()

def prewarm(proc: JobProcess):
    # Fixed VAD timing (1.0 seconds wait)
    proc.userdata["vad"] = silero.VAD.load(
        min_silence_duration=1.0, 
        min_speech_duration=0.1
    )

server.setup_fnc = prewarm

@server.rtc_session()
async def entrypoint(ctx: JobContext):
    ctx.log_context_fields = {"room": ctx.room.name}
    
    # --- GET API KEY EXPLICITLY ---
    api_key = os.getenv("GOOGLE_API_KEY")
    if not api_key:
        logger.error("❌ GOOGLE_API_KEY is missing from .env file!")

    session = AgentSession(
        stt=deepgram.STT(model="nova-3"),
        
        # --- FIXED MODEL NAME ---
        # 1. Used 'gemini-2.0-flash' (removed -exp for better stability)
        # 2. Passed api_key explicitly to ensure the plugin sees it
        llm=google.LLM(
            model="gemini-2.0-flash",
            api_key=api_key
        ),
        
        tts=deepgram.TTS(),
        turn_detection=MultilingualModel(),
        vad=ctx.proc.userdata["vad"],
        preemptive_generation=True,
        
        # Manual interruptions only
        allow_interruptions=False,
        discard_audio_if_uninterruptible=False,
    )

    usage_collector = metrics.UsageCollector()

    @session.on("metrics_collected")
    def _on_metrics_collected(ev: MetricsCollectedEvent):
        metrics.log_metrics(ev.metrics)
        usage_collector.collect(ev.metrics)

    # --- INTERRUPTION LOGIC ---
    # --- INTERRUPTION LOGIC ---
    @session.on("user_input_transcribed")
    def on_user_input_transcribed(ev: UserInputTranscribedEvent):
        # CHANGED: 'result' is now 'transcription' in the new update
        text = ev.transcription.text.lower()
        
        if session.agent.status in ["speaking", "thinking"]:
            # Check if user said a STOP_WORD
            should_stop = any(word in text for word in STOP_WORDS)
            
            if should_stop:
                logger.info(f"🛑 KEYWORD DETECTED: '{text}' -> Stopping Agent.")
                session.interrupt()
    async def log_usage():
        summary = usage_collector.get_summary()
        logger.info(f"Usage: {summary}")

    ctx.add_shutdown_callback(log_usage)

    await session.start(
        agent=MyAgent(),
        room=ctx.room,
        room_options=room_io.RoomOptions(
            audio_input=room_io.AudioInputOptions(),
        ),
    )

if __name__ == "__main__":
    cli.run_app(server)