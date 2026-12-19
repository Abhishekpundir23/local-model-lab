"""Optional Playwright check for a packaged Linux app and preseeded cache.

The app runs offline for the inference test. The layout test inspects a fresh
recommendation without clicking Download. No external page requests are allowed.
"""
import argparse
import json
import re
import subprocess
import tempfile
import time
from pathlib import Path

from playwright.sync_api import sync_playwright


def require(ok, reason):
    if not ok:
        raise RuntimeError(reason)


def exercise(browser, app, cache, out, live):
    args = [str(app.resolve()), "-no-browser", "-cache-dir", str(cache)]
    if live:
        args.append("-offline")
    context = browser.new_context(viewport={"width": 1536, "height": 1024}, service_workers="block")
    page = context.new_page()
    problems = []
    page.on("pageerror", lambda _: problems.append("page error"))
    proc = subprocess.Popen(args, stdout=subprocess.PIPE, text=True)
    try:
        url = proc.stdout.readline().strip()
        require(re.fullmatch(r"http://127\.0\.0\.1:\d+/#\w+", url), "Missing loopback URL")
        local = url.split("#")[0]

        def route(request):
            if request.request.url.startswith(local):
                request.continue_()
            else:
                problems.append("unexpected external page request")
                request.abort()

        def capture(name, width, height):
            page.set_viewport_size({"width": width, "height": height})
            require(page.evaluate("document.body.scrollWidth <= window.innerWidth"), "Horizontal overflow")
            page.screenshot(path=out / (name + ".png"), full_page=True)

        context.route("**/*", route)
        page.goto(url)
        page.locator("#start").wait_for()
        page.click("#scan")
        page.locator("#scan:enabled").wait_for()
        page.mouse.move(10, 10)
        if not live:
            for w, h in [(1536, 1024), (1280, 720), (390, 844), (320, 640)]:
                capture("setup-" + str(w), w, h)
            require("Download" in page.inner_text("#start"), "No viable fresh plan")
        else:
            require(page.inner_text("#start").strip() == "Start chat", "No viable cached model")
            page.click("#start")
            # A fast local start can finish before the first elapsed second.
            page.wait_for_selector("#elapsed:visible:not(:empty), #chat:visible, #error:visible", timeout=320000)
            require(not page.is_visible("#error"), "Setup failed")
            startup = None
            if page.is_visible("#elapsed"):
                startup = page.text_content("#phase") + page.text_content("#elapsed")
                require(re.fullmatch(r"Starting Qwen3[.]5 [24]B · [1-9][0-9]* s", startup),
                        "Startup phase or elapsed time missing")
                require(page.get_attribute("#progress", "value") is None, "Unknown progress shown as a fraction")
                capture("starting", 1280, 720)
            page.locator("#chat").wait_for(timeout=320000)
            model = page.inner_text("#activeModel")
            capture("welcome", 1280, 780)
            prompt = "Reply with only the room number. The delivery is in room 528. Which room?"
            page.fill("#prompt", prompt)
            start = time.monotonic()
            page.press("#prompt", "Enter")
            page.locator(".assistant span").filter(has_text=re.compile(r"^(?!Thinking…).+")).wait_for(timeout=120000)
            first = time.monotonic() - start
            page.locator("#prompt:enabled").wait_for(timeout=120000)
            elapsed = time.monotonic() - start
            answer = page.inner_text(".assistant span")
            capture("answer", 1280, 800)
            capture("answer-mobile", 375, 770)
            require(answer.strip() == "528", "Incorrect extraction")
            page.click("#reset")
            require(page.locator(".turn").count() == 0, "Turns remain after New chat")
            page.fill("#prompt", "Write a short poem about the sea.")
            page.click("#send")
            page.click('[aria-label="Stop response"]')
            page.locator("#prompt:enabled").wait_for()
            page.click("#unload")
            page.locator("#start").wait_for()
            require(not page.is_visible("#error"), "Unexpected unload error")
        page.click("#quit")
        page.locator("#closed").wait_for()
        require(proc.wait(timeout=15) == 0, "Launcher did not exit cleanly")
        require(not problems, str(problems))
        if live:
            print(json.dumps(dict(browser=browser.version, model=model, prompt=prompt, answer=answer,
                                  startup=startup, submit_to_observed_text_s=first, submit_to_enabled_s=elapsed,
                                  external_page_requests=0, cleared=True, cancelled=True, stopped=True)))
    finally:
        if proc.poll() is None:
            proc.terminate()
            proc.wait(timeout=15)
        context.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("app", "cache", "out"):
        parser.add_argument("--" + flag, type=Path, required=True)
    parser.add_argument("--chromium", help="Optional Chromium executable")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    with sync_playwright() as pw, tempfile.TemporaryDirectory() as temp:
        browser = pw.chromium.launch(executable_path=args.chromium)
        try:
            exercise(browser, args.app, Path(temp), args.out, live=False)
            exercise(browser, args.app, args.cache, args.out, live=True)
        finally:
            browser.close()
