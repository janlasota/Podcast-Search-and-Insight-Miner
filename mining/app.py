# run: python app.py   then open http://127.0.0.1:9090
import asyncio
import logging

import gradio as gr
import uvicorn
from fastapi import FastAPI
from fastapi.responses import RedirectResponse

from explorer import PAGE_STYLE as EXPLORER_STYLE, demo as explorer_page
from search import CSS as SEARCH_STYLE, demo as search_page
from viewer import CSS as VIEWER_STYLE, demo as viewer_page

PORT = 9090

app = FastAPI()


@app.get("/explorer")
def redirect_to_explorer():
    return RedirectResponse("/explorer/")


@app.get("/search")
def redirect_to_search():
    return RedirectResponse("/search/")


app = gr.mount_gradio_app(app, explorer_page, path="/explorer", theme=gr.themes.Soft(), css=EXPLORER_STYLE, show_error=True)
app = gr.mount_gradio_app(app, search_page, path="/search", theme=gr.themes.Soft(), css=SEARCH_STYLE, show_error=True)
app = gr.mount_gradio_app(app, viewer_page, path="/", theme=gr.themes.Soft(), css=VIEWER_STYLE, show_error=True)

# ignore all the annoying error close logs
class HideShutdownCancelErrors(logging.Filter):
    def filter(self, record):
        if str(record.msg).startswith("Exception in ASGI application") and record.exc_info:
            if isinstance(record.exc_info[1], asyncio.CancelledError):
                return False
        if str(record.msg).startswith("Cancel ") and "timeout graceful shutdown exceeded" in str(record.msg):
            return False
        return True


if __name__ == "__main__":
    logging.getLogger("uvicorn.error").addFilter(HideShutdownCancelErrors())
    uvicorn.run(app, host="127.0.0.1", port=PORT, timeout_graceful_shutdown=2)
