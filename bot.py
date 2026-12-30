import asyncio
import logging
import os
import time
from aiohttp import web
import discord
from discord.ext import commands, tasks
from dotenv import load_dotenv

load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
log = logging.getLogger("silent_vc_bot")

TOKEN = os.getenv("DISCORD_TOKEN", "").strip()
GUILD_ID = int(os.getenv("GUILD_ID", "0"))
TARGET_VC_ID = int(os.getenv("TARGET_VC_ID", "0"))
PORT = int(os.getenv("PORT", "10000"))

if not TOKEN or not GUILD_ID or not TARGET_VC_ID:
    raise RuntimeError("Missing DISCORD_TOKEN, GUILD_ID, or TARGET_VC_ID environment variables.")


def format_duration(seconds: float) -> str:
    total = int(seconds)
    hours, rem = divmod(total, 3600)
    minutes, secs = divmod(rem, 60)
    return f"{hours}h {minutes}m {secs}s"


class SilentVCBot(commands.Bot):
    def __init__(self):
        intents = discord.Intents.default()
        intents.message_content = True
        intents.guilds = True
        intents.voice_states = True
        super().__init__(command_prefix="!", intents=intents)

        self.manual_leave = False
        self.vc_lock = asyncio.Lock()
        self.vc_connected_since: float | None = None
        self.total_vc_seconds: float = 0.0
        self.web_runner: web.AppRunner | None = None

    async def setup_hook(self):
        await self._start_keepalive_server()

    async def _start_keepalive_server(self):
        async def health(_request):
            return web.Response(text="OK", status=200)

        app = web.Application()
        app.router.add_get("/", health)
        app.router.add_head("/", health)
        app.router.add_get("/health", health)
        app.router.add_head("/health", health)

        self.web_runner = web.AppRunner(app)
        await self.web_runner.setup()
        site = web.TCPSite(self.web_runner, "0.0.0.0", PORT)
        await site.start()
        log.info("Keep-alive HTTP server listening on 0.0.0.0:%s", PORT)

    async def close(self):
        if self.web_runner:
            await self.web_runner.cleanup()
        await super().close()

    def _record_disconnect(self):
        if self.vc_connected_since is not None:
            self.total_vc_seconds += time.time() - self.vc_connected_since
            self.vc_connected_since = None

    async def ensure_in_vc(self) -> bool:
        if self.manual_leave:
            return False

        async with self.vc_lock:
            guild = self.get_guild(GUILD_ID)
            if not guild:
                log.error("Guild %s not found. Check GUILD_ID and bot membership.", GUILD_ID)
                return False

            channel = guild.get_channel(TARGET_VC_ID)
            if not isinstance(channel, discord.VoiceChannel):
                log.error("Voice channel %s not found.", TARGET_VC_ID)
                return False

            vc = guild.voice_client

            # Already connected
            if vc and vc.is_connected():
                if vc.channel.id != TARGET_VC_ID:
                    await vc.move_to(channel)
                    log.info("Moved back to target VC '%s'.", channel.name)
                if self.vc_connected_since is None:
                    self.vc_connected_since = time.time()
                return True

            # Clean up stale VoiceClient before reconnecting
            if vc and not vc.is_connected():
                try:
                    await vc.disconnect(force=True)
                except Exception:
                    pass

            try:
                await channel.connect(
                    reconnect=True,
                    timeout=30.0,
                    self_deaf=True,
                    self_mute=True,
                )
                self.vc_connected_since = time.time()
                log.info("Joined VC '%s' (%s) in silent mode.", channel.name, channel.id)
                return True
            except Exception as e:
                log.error("Failed to connect to VC: %s", e)
                return False

    @tasks.loop(seconds=60)
    async def watchdog(self):
        # Long interval avoids colliding with discord.py's internal reconnects
        if self.manual_leave:
            return

        guild = self.get_guild(GUILD_ID)
        vc = guild.voice_client if guild else None

        if not vc or not vc.is_connected() or vc.channel.id != TARGET_VC_ID:
            log.warning("Watchdog: bot not in target VC. Reconnecting...")
            await self.ensure_in_vc()

        # Update visible bot status with current session time
        if self.vc_connected_since is not None:
            session_str = format_duration(time.time() - self.vc_connected_since)
            await self.change_presence(
                activity=discord.Activity(
                    type=discord.ActivityType.listening,
                    name=f"VC | {session_str}",
                )
            )

    @watchdog.before_loop
    async def before_watchdog(self):
        await self.wait_until_ready()


bot = SilentVCBot()


@bot.event
async def on_ready():
    log.info("Logged in as %s (ID: %s)", bot.user, bot.user.id)
    if not bot.manual_leave:
        await bot.ensure_in_vc()
    if not bot.watchdog.is_running():
        bot.watchdog.start()


@bot.event
async def on_voice_state_update(
    member: discord.Member,
    before: discord.VoiceState,
    after: discord.VoiceState,
):
    if member.id != bot.user.id:
        return

    # Bot got disconnected or kicked
    if before.channel is not None and after.channel is None:
        bot._record_disconnect()
        if not bot.manual_leave:
            log.warning("Disconnected from VC. Waiting 8s before checking reconnect...")
            await asyncio.sleep(8)
            await bot.ensure_in_vc()

    # Bot got dragged to a different VC
    elif after.channel is not None and after.channel.id != TARGET_VC_ID:
        if not bot.manual_leave:
            await asyncio.sleep(3)
            await bot.ensure_in_vc()


# --- COMMANDS ---

@bot.command()
async def join(ctx: commands.Context):
    bot.manual_leave = False
    ok = await bot.ensure_in_vc()
    if ok:
        await ctx.send("Joined target VC in silent mode.")
    else:
        await ctx.send("Could not join target VC. Check logs and permissions.")


@bot.command()
@commands.has_permissions(administrator=True)
async def leave(ctx: commands.Context):
    bot.manual_leave = True
    bot._record_disconnect()
    vc = ctx.guild.voice_client
    if vc:
        await vc.disconnect(force=True)
        await ctx.send("Disconnected from VC. Auto-rejoin paused until `!join`.")
    else:
        await ctx.send("Bot is not in a VC.")


@leave.error
async def leave_error(ctx: commands.Context, error):
    if isinstance(error, commands.MissingPermissions):
        await ctx.send("Only Administrators can use `!leave`.")


@bot.command()
async def status(ctx: commands.Context):
    vc = ctx.guild.voice_client
    connected = bool(vc and vc.is_connected())
    current_session = (time.time() - bot.vc_connected_since) if (connected and bot.vc_connected_since) else 0.0
    total_time = bot.total_vc_seconds + current_session

    await ctx.send(
        f"**Silent VC Status**\n"
        f"- Connected: `{'Yes (' + vc.channel.name + ')' if connected else 'No'}`\n"
        f"- Current continuous session: `{format_duration(current_session)}`\n"
        f"- Total VC time since startup: `{format_duration(total_time)}`\n"
        f"- Auto-rejoin: `{'Paused (!leave)' if bot.manual_leave else 'Active'}`"
    )


bot.run(TOKEN)
