"""Drive the local playground in a headless browser and save one screenshot per task."""
import os, sys, time
from playwright.sync_api import sync_playwright
URL, TOKEN, OUT = "http://127.0.0.1:8599", os.environ["FLYMIND_ACCESS_TOKEN"], sys.argv[1]
os.makedirs(OUT, exist_ok=True)
HIDE = 'section[data-testid="stSidebar"],header[data-testid="stHeader"],[data-testid="stSidebarCollapsedControl"]{display:none!important}'
def choose(page, label, option):
    page.get_by_label(label, exact=True).locator("visible=true").first.click()
    page.get_by_role("option", name=option, exact=True).click()
    time.sleep(1.5)
def settext(t):
    ta = pg.locator("textarea").locator("visible=true").first
    ta.fill(t); ta.press("Control+Enter"); time.sleep(2)
pg = None
with sync_playwright() as p:
    b = p.chromium.launch()
    pg = b.new_page(viewport={"width": 1500, "height": 1250}, device_scale_factor=2)
    pg.goto(URL); pg.wait_for_selector('input[type="password"]', timeout=120000)
    pg.fill('input[type="password"]', TOKEN); pg.keyboard.press("Enter")
    pg.get_by_role("tab", name="Sentiment").wait_for(timeout=600000)
    time.sleep(3)
    pg.screenshot(path=f"{OUT}/home.png")
    pg.add_style_tag(content=HIDE)
    def run(tab, button, done, name, pre=None, wait=600000, after=2.5):
        pg.get_by_role("tab", name=tab, exact=True).click(); time.sleep(1)
        if pre: pre()
        pg.get_by_role("button", name=button, exact=True).locator("visible=true").click()
        pg.get_by_text(done).locator("visible=true").first.wait_for(timeout=wait)
        time.sleep(after)
        pg.screenshot(path=f"{OUT}/{name}.png"); print("shot", name, flush=True)
    run("Sentiment", "Analyse sentiment", "confident", "sentiment", lambda: settext("The nurses were kind and explained everything, though the wait in the clinic was far too long."))
    run("Clinical specialty", "Classify", "tokens ·", "specialty")
    run("ICD-10 coding", "Suggest codes", "threshold", "icd")
    run("Similar notes", "Search", "Neighbours vote", "similar")
    run("Brain view", "Show brain activity", "Most active populations", "brain", after=6)
    run("Summarize", "Summarize", "wrote", "summary")
    b.close()
print("SHOTS_DONE")
