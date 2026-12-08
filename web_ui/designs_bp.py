"""Compatibility with the old prototype addresses: the four chosen prototypes are now sections of the application
(web_ui/pages_bp.py). /design/<N> and /designs redirect to the sections; no product logic here.
"""
from flask import Blueprint, abort, redirect

bp = Blueprint("designs", __name__)

# old prototype number -> final section (number 3 was discarded)
MOVED = {1: "/copilot", 2: "/guided", 4: "/control", 5: "/catalog"}


@bp.route("/designs")
def designs_index():
    return redirect("/", code=302)


@bp.route("/design/<int:n>")
def design_page(n):
    if n not in MOVED:
        abort(404)
    return redirect(MOVED[n], code=302)
