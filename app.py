import os
import asyncio
import logging
from fastapi import FastAPI, BackgroundTasks
from dotenv import load_dotenv

from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.task import PipelineTask, PipelineParams
from pipecat.pipeline.runner import PipelineRunner
from pipecat.services.deepgram.stt import DeepgramSTTService
from pipecat.services.cartesia.tts import CartesiaTTSService
from pipecat.services.openrouter.llm import OpenRouterLLMService
from pipecat.processors.aggregators.openai_llm_context import OpenAILLMContext
from pipecat.audio.vad.silero import SileroVADAnalyzer
from pipecat.audio.vad.vad_analyzer import VADParams
from pipecat.processors.filters.stt_mute_filter import STTMuteFilter, STTMuteConfig, STTMuteStrategy
from pipecat.audio.interruptions.min_words_interruption_strategy import MinWordsInterruptionStrategy

# Correct SmallWebRTC imports
from pipecat.transports.smallwebrtc.transport import SmallWebRTCTransport
from pipecat.transports.smallwebrtc.connection import SmallWebRTCConnection
from pipecat.transports.base_transport import TransportParams

from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse

from fastapi import FastAPI, BackgroundTasks
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Set up logging
logging.basicConfig(
    level=logging.DEBUG,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

app = FastAPI()


# Serve the 'static' folder
app.mount("/static", StaticFiles(directory="static"), name="static")

# Optional root endpoint to open HTML easily
@app.get("/")
async def root():
    return FileResponse("static/voice.html")



async def run_pipeline(webrtc_connection: SmallWebRTCConnection):
    logger.info("Starting pipeline setup...")
    
    try:
        # Set up services with API keys
        logger.info("Initializing services...")
        
        stt = DeepgramSTTService(
            api_key=os.getenv("DEEPGRAM_API_KEY")
        )
        logger.info("✓ Deepgram STT service initialized")

        llm = OpenRouterLLMService(
            api_key=os.getenv("OPENROUTER_API_KEY"),
            model="deepseek/deepseek-chat-v3.1:free"
        )
        logger.info("✓ OpenRouter LLM service initialized")

        
        tts = CartesiaTTSService(
        api_key=os.getenv("CARTESIA_API_KEY"),
        voice_id="79a125e8-cd45-4c13-8a67-188112f4dd22",  # British Lady
        model="sonic-2"  # Optional: specify model
        )
        # Set up SmallWebRTC transport
        logger.info("Setting up SmallWebRTC transport...")
        transport = SmallWebRTCTransport(
        params=TransportParams(
        audio_in_enabled=True,
        audio_out_enabled=True,
        vad_analyzer=SileroVADAnalyzer(params=VADParams(stop_secs=0.2)),
         ),
        webrtc_connection=webrtc_connection,
        )
        logger.info("✓ SmallWebRTC transport configured")

        # Create conversation context
        messages = [{
            "role": "system", 
            "content": "You are a helpful AI assistant. Keep responses brief and conversational."
        }]

        context = OpenAILLMContext(messages)
        context_aggregator = llm.create_context_aggregator(context)
        logger.info("✓ Conversation context created")

        # Set up STT muting for smooth interruption handling
        stt_mute_filter = STTMuteFilter(
            config=STTMuteConfig(strategies={
                STTMuteStrategy.FIRST_SPEECH,
                STTMuteStrategy.FUNCTION_CALL,
            })
        )
        logger.info("✓ STT mute filter configured")

        # Build the pipeline
        logger.info("Building pipeline...")
        pipeline = Pipeline([
            transport.input(),
            stt,
            stt_mute_filter,
            context_aggregator.user(),
            llm,
            tts,
            transport.output(),
            context_aggregator.assistant()
        ])
        logger.info("✓ Pipeline built successfully")

        # Configure the task
        task = PipelineTask(
            pipeline,
            params=PipelineParams(
                allow_interruptions=True,
                enable_metrics=True,
                enable_usage_metrics=True,
                interruption_strategies=[MinWordsInterruptionStrategy(min_words=3)]
            )
        )
        logger.info("✓ Pipeline task configured")

        # Run the pipeline
        logger.info("Starting pipeline runner...")
        runner = PipelineRunner()
        await runner.run(task)
        
    except Exception as e:
        logger.error(f"Error in pipeline: {e}", exc_info=True)
        raise

@app.post("/api/offer")
async def offer(request: dict, background_tasks: BackgroundTasks):
    """WebRTC offer/answer endpoint for SmallWebRTC"""
    logger.info("Received WebRTC offer")
    
    # Create WebRTC connection
    
    webrtc_connection = SmallWebRTCConnection()
    await webrtc_connection.initialize(
    sdp=request["sdp"],
    type=request["type"]
    )
    # Start the bot in background
    background_tasks.add_task(run_pipeline, webrtc_connection)
    
    # Return the answer
    answer = webrtc_connection.get_answer()
    logger.info("Returning WebRTC answer")
    
    return {"sdp": answer["sdp"], "type": answer["type"]}


@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {"status": "healthy", "message": "Pipecat SmallWebRTC server is running"}



if __name__ == "__main__":
    # Check environment variables
    required_env_vars = ["DEEPGRAM_API_KEY", "OPENROUTER_API_KEY"]
    missing_vars = [var for var in required_env_vars if not os.getenv(var)]
    
    if missing_vars:
        logger.error(f"Missing required environment variables: {missing_vars}")
        exit(1)
    
    logger.info("Starting Pipecat SmallWebRTC Voice AI Server...")
    logger.info("Environment variables checked ✓")
    logger.info("WebRTC endpoint: http://localhost:8000/api/offer")
    logger.info("Health check: http://localhost:8000/health")
    
    import uvicorn
    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=True, log_level="debug")

    