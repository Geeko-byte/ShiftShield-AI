"""Main Flask application for ShiftShield AI."""

from flask import Flask, jsonify, render_template, request

from config import Config
from services.background_scheduler import (
    get_scheduler_manager,
    should_start_background_scheduler,
)
from services.predictor_service import predict_hour_risk
from services.sample_data import (
    add_task,
    add_worker,
    delete_task,
    get_site,
    toggle_worker_status,
)
from services.scheduler_service import get_schedule_summary
from services.validators import (
    validate_city_query,
    validate_identifier,
    validate_risk_payload,
    validate_site_key,
    validate_task_payload,
    validate_worker_payload,
    validate_worker_status_payload,
)
from services.weather_service import WeatherServiceError, get_site_weather


def _error_response(message, status_code=400):
    """Build a consistent JSON error payload."""
    return jsonify({"status": "error", "error": message}), status_code


def create_app():
    """Application factory creating and configuring the Flask app."""
    app = Flask(__name__, template_folder="templates", static_folder="static")
    app.config.from_object(Config)

    @app.after_request
    def apply_security_headers(response):
        """Attach baseline HTTP security headers to every response."""
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("X-Frame-Options", "SAMEORIGIN")
        response.headers.setdefault("Referrer-Policy", "strict-origin-when-cross-origin")
        if request.path.startswith("/api/"):
            response.headers.setdefault("Cache-Control", "no-store")
        return response

    # ------------------------------------------------------------------
    # Frontend Page Routes (Serve Existing HTML/CSS/JS Dashboard)
    # ------------------------------------------------------------------
    @app.route("/")
    @app.route("/dashboard")
    @app.route("/workers")
    @app.route("/tasks")
    @app.route("/weather")
    @app.route("/risk-prediction")
    def serve_dashboard():
        """Serve the existing single-page dashboard HTML for all UI routes."""
        return render_template("index.html")

    # ------------------------------------------------------------------
    # JSON API Endpoints
    # ------------------------------------------------------------------
    @app.get("/api/health")
    def health_check():
        """Verify the Flask backend is running and report ML model status."""
        from services.predictor_service import _MODEL_BUNDLE, _MODEL_LOAD_ERROR
        model_status = "loaded" if _MODEL_BUNDLE is not None else "unavailable"
        return jsonify({
            "status": "ok",
            "app": Config.APP_NAME,
            "mode": "sample-data",
            "mlModel": {
                "status": model_status,
                "name": _MODEL_BUNDLE.get("selected_model") if _MODEL_BUNDLE else None,
                "error": _MODEL_LOAD_ERROR,
            }
        })

    @app.get("/api/model-info")
    def api_model_info():
        """Return metadata and global feature importance from the loaded ML model."""
        from services.predictor_service import (
            _MODEL_BUNDLE,
            _MODEL_LOAD_ERROR,
            get_global_explanation,
        )
        if _MODEL_BUNDLE is None:
            return _error_response(
                f"ML model not loaded: {_MODEL_LOAD_ERROR or 'unknown reason'}", 503
            )
        bundle = _MODEL_BUNDLE
        return jsonify({
            "status": "ok",
            "selectedModel": bundle.get("selected_model"),
            "classes": bundle.get("classes"),
            "features": bundle.get("features"),
            "trainRows": bundle.get("train_rows"),
            "testRows": bundle.get("test_rows"),
            "classDistribution": bundle.get("class_distribution"),
            "imbalanceHandling": bundle.get("imbalance_handling"),
            "disclaimer": bundle.get("data_disclaimer"),
            "evaluation": bundle.get("evaluation", {}),
            "globalFeatureImportance": get_global_explanation(),
        })

    @app.get("/api/dashboard")
    def api_dashboard():
        """Return combined dashboard data (weather, workers, tasks, schedule) for a site."""
        ok, err, site_key = validate_site_key(request.args.get("site"))
        if not ok:
            return _error_response(err, 400)

        site = get_site(site_key)
        ok_city, err_city, city = validate_city_query(request.args.get("city"))
        if not ok_city:
            return _error_response(err_city, 400)

        weather_warning = None
        if city:
            try:
                weather = get_site_weather(city=city)
            except WeatherServiceError as exc:
                weather = get_site_weather(site_key=site_key)
                weather_warning = (
                    f"{exc.message} Showing offline sample data for {site['name']}."
                )
        else:
            weather = get_site_weather(site_key=site_key)

        schedule = get_schedule_summary(site_key, mode="ai")
        scheduler_status = get_scheduler_manager().get_status(site_key=site_key)

        return jsonify(
            {
                "status": "ok",
                "site": site_key,
                "name": weather["siteName"] if city and not weather_warning else site["name"],
                "condition": weather["condition"],
                "weatherSource": weather.get("source", "sample-data"),
                "isLiveWeather": weather.get("isLive", False),
                "lastUpdated": weather.get("lastUpdated"),
                "fetchedAtUtc": weather.get("fetchedAtUtc"),
                "weatherWarning": weather_warning,
                "currentHourIndex": weather["currentHourIndex"],
                "hourly": weather["hourly"],
                "currentWeather": weather["current"],
                "workers": site["workers"],
                "tasks": site["tasks"],
                "schedule": schedule,
                "schedulerStatus": {
                    "runnerActive": scheduler_status["runnerActive"],
                    "instanceId": scheduler_status["instanceId"],
                    "lastRunAt": scheduler_status["lastRunAt"],
                    "runCount": scheduler_status["runCount"],
                    "failureCount": scheduler_status["failureCount"],
                    "alerts": scheduler_status["alerts"],
                    "latestJob": scheduler_status["latestJob"],
                },
            }
        )

    @app.get("/api/workers")
    def api_list_workers():
        """Return crew roster for a site with optional acclimation and search filters."""
        ok, err, site_key = validate_site_key(request.args.get("site"))
        if not ok:
            return _error_response(err, 400)

        site = get_site(site_key)
        workers = site["workers"]

        acclimation = request.args.get("acclimation")
        if acclimation and acclimation != "all":
            if acclimation not in Config.VALID_ACCLIMATION:
                return _error_response(
                    f"Invalid acclimation filter '{acclimation}'.", 400
                )
            workers = [w for w in workers if w["acclimation"] == acclimation]

        search = (request.args.get("search") or "").strip().lower()
        if search:
            workers = [
                w
                for w in workers
                if search in w["name"].lower()
                or search in w["role"].lower()
                or search in w["id"].lower()
            ]

        return jsonify(
            {
                "status": "ok",
                "site": site_key,
                "count": len(workers),
                "workers": workers,
            }
        )

    @app.post("/api/workers")
    def api_create_worker():
        """Validate input JSON and add a new worker to the site roster."""
        payload = request.get_json(silent=True)
        ok, err, cleaned = validate_worker_payload(payload)
        if not ok:
            return _error_response(err, 400)

        worker = add_worker(cleaned["site"], cleaned)
        return jsonify({"status": "ok", "worker": worker}), 201

    @app.patch("/api/workers/<worker_id>/status")
    def api_update_worker_status(worker_id):
        """Toggle or update a worker's field/shade-break status."""
        ok_id, err_id, clean_id = validate_identifier(worker_id, label="worker ID")
        if not ok_id:
            return _error_response(err_id, 400)

        payload = request.get_json(silent=True)
        if payload is None and request.args.get("site"):
            payload = {"site": request.args.get("site")}

        ok, err, cleaned = validate_worker_status_payload(payload)
        if not ok:
            return _error_response(err, 400)

        updated = toggle_worker_status(cleaned["site"], clean_id, cleaned["status"])
        if updated is None:
            return _error_response(
                f"Worker '{clean_id}' not found at site '{cleaned['site']}'.", 404
            )
        return jsonify({"status": "ok", "worker": updated})

    @app.get("/api/tasks")
    def api_list_tasks():
        """Return outdoor tasks for a site with optional intensity filter."""
        ok, err, site_key = validate_site_key(request.args.get("site"))
        if not ok:
            return _error_response(err, 400)

        site = get_site(site_key)
        tasks = site["tasks"]

        intensity = request.args.get("intensity")
        if intensity and intensity != "all":
            if intensity not in Config.VALID_INTENSITIES:
                return _error_response(f"Invalid intensity filter '{intensity}'.", 400)
            tasks = [t for t in tasks if t["intensity"] == intensity]

        return jsonify(
            {
                "status": "ok",
                "site": site_key,
                "count": len(tasks),
                "tasks": tasks,
            }
        )

    @app.post("/api/tasks")
    def api_create_task():
        """Validate input JSON and create a new outdoor task."""
        payload = request.get_json(silent=True)
        ok, err, cleaned = validate_task_payload(payload)
        if not ok:
            return _error_response(err, 400)

        task = add_task(cleaned["site"], cleaned)
        return jsonify({"status": "ok", "task": task}), 201

    @app.delete("/api/tasks/<task_id>")
    def api_delete_task(task_id):
        """Remove an existing task by ID from the specified site."""
        ok_id, err_id, clean_id = validate_identifier(task_id, label="task ID")
        if not ok_id:
            return _error_response(err_id, 400)

        ok, err, site_key = validate_site_key(request.args.get("site"))
        if not ok:
            return _error_response(err, 400)

        deleted = delete_task(site_key, clean_id)
        if not deleted:
            return _error_response(
                f"Task '{clean_id}' not found at site '{site_key}'.", 404
            )
        return jsonify({"status": "ok", "deletedId": clean_id})

    @app.get("/api/weather")
    def api_weather():
        """Return live Open-Meteo weather for a city, or sample site weather."""
        raw_city = request.args.get("city")
        ok_city, err_city, city = validate_city_query(raw_city)
        if not ok_city:
            return _error_response(err_city, 400)

        if city:
            try:
                weather = get_site_weather(city=city)
            except WeatherServiceError as exc:
                return (
                    jsonify(
                        {
                            "status": "error",
                            "error": exc.message,
                            "fallbackAvailable": True,
                            "fallbackMessage": (
                                "Live Open-Meteo weather is unavailable. "
                                "Continuing with offline sample site data until connection recovers."
                            ),
                        }
                    ),
                    exc.status_code,
                )
            return jsonify({"status": "ok", **weather})

        ok, err, site_key = validate_site_key(request.args.get("site"))
        if not ok:
            return _error_response(err, 400)

        weather = get_site_weather(site_key=site_key)
        return jsonify({"status": "ok", **weather})

    @app.post("/api/risk-prediction")
    @app.post("/api/predict-risk")
    def api_risk_prediction():
        """Predict heat risk for custom weather and workload inputs via the trained ML model."""
        payload = request.get_json(silent=True)
        ok, err, cleaned = validate_risk_payload(payload)
        if not ok:
            return _error_response(err, 400)

        # Resolve solar radiation from either solarWm2 or legacy uv field
        solar_wm2 = cleaned.get("solarWm2")
        uv = cleaned.get("uv")

        prediction = predict_hour_risk(
            temp_c=cleaned["tempC"],
            humidity=cleaned["humidity"],
            wind=cleaned["wind"],
            uv=uv,
            solar_wm2=solar_wm2,
            workload=cleaned["workload"],
            sun_exposure=cleaned.get("sunExposure", "Direct Sun"),
            clothing_category=cleaned.get("clothing", "Standard Work Clothes"),
            worker_acclimatisation=cleaned.get("acclimation", "Acclimatised"),
            hour_of_day=cleaned.get("hourOfDay", 13),
            work_duration_hours=cleaned.get("workDuration"),
        )
        return jsonify({"status": "ok", "input": cleaned, "prediction": prediction})

    @app.get("/api/schedule")
    def api_schedule():
        """Return optimized or baseline hourly shift schedule for a site."""
        ok, err, site_key = validate_site_key(request.args.get("site"))
        if not ok:
            return _error_response(err, 400)

        mode = (request.args.get("mode") or "ai").strip().lower()
        if mode not in Config.VALID_SCHEDULE_MODES:
            return _error_response(
                f"Invalid mode '{mode}'. Choose 'ai' or 'original'.", 400
            )

        summary = get_schedule_summary(site_key, mode=mode)
        return jsonify({"status": "ok", **summary})

    @app.post("/api/scheduler/run")
    def api_scheduler_run():
        """Queue a non-blocking background schedule recalculation job."""
        payload = request.get_json(silent=True) or {}
        ok, err, site_key = validate_site_key(payload.get("site") or request.args.get("site"))
        if not ok:
            return _error_response(err, 400)

        mode = (payload.get("mode") or "ai").strip().lower()
        if mode not in Config.VALID_SCHEDULE_MODES:
            return _error_response(
                f"Invalid mode '{mode}'. Choose 'ai' or 'original'.", 400
            )

        job = get_scheduler_manager().trigger_async(site_key=site_key, mode=mode)
        return jsonify({"status": "ok", "job": job}), 202

    @app.get("/api/scheduler/status")
    def api_scheduler_status():
        """Return background scheduler status, alerts, and latest job state."""
        site_arg = request.args.get("site")
        site_key = None
        if site_arg:
            ok, err, site_key = validate_site_key(site_arg)
            if not ok:
                return _error_response(err, 400)

        job_id = (request.args.get("jobId") or "").strip() or None
        status_payload = get_scheduler_manager().get_status(
            site_key=site_key, job_id=job_id
        )
        return jsonify({"status": "ok", **status_payload})

    # ------------------------------------------------------------------
    # Global Error Handlers
    # ------------------------------------------------------------------
    @app.errorhandler(400)
    def handle_bad_request(error):
        """Return clean JSON 400 for malformed requests."""
        return _error_response("Invalid or malformed request.", 400)

    @app.errorhandler(404)
    def handle_not_found(error):
        """Return JSON 404 for API endpoints and clean message for unknown routes."""
        if request.path.startswith("/api/"):
            return _error_response("API endpoint not found.", 404)
        return _error_response("Page not found.", 404)

    @app.errorhandler(405)
    def handle_method_not_allowed(error):
        """Return JSON 405 when HTTP method is not supported on a route."""
        return _error_response("HTTP method not allowed for this route.", 405)

    @app.errorhandler(413)
    def handle_payload_too_large(error):
        """Reject oversized request bodies cleanly."""
        return _error_response("Request payload exceeds maximum allowed size.", 413)

    @app.errorhandler(500)
    def handle_server_error(error):
        """Return safe JSON 500 error without exposing internal stack traces."""
        app.logger.exception("Unhandled server error: %s", error)
        return _error_response("An unexpected server error occurred.", 500)

    @app.errorhandler(Exception)
    def handle_unexpected_exception(error):
        """Catch-all handler ensuring internal tracebacks never leak to clients."""
        app.logger.exception("Unexpected exception on %s: %s", request.path, error)
        return _error_response("An unexpected server error occurred.", 500)

    return app


app = create_app()

if __name__ == "__main__":
    if should_start_background_scheduler(app):
        get_scheduler_manager().start()
    app.run(host=Config.HOST, port=Config.PORT, debug=Config.DEBUG)
