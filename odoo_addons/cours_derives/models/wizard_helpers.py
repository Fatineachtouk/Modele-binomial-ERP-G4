"""Aides pures pour le preremplissage des assistants."""

CANDIDATES = {
    "option_type": ["option_type", "type_option", "kind"],
    "spot": ["S0", "spot", "s0", "spot_price"],
    "strike": ["K", "strike", "k"],
    "maturity": ["T", "maturity", "maturite"],
    "rate": ["r", "rate", "taux"],
    "volatility": ["sigma", "volatility", "vol"],
    "n_steps": ["nb_pas", "n_steps"],
}


def candidate_names():

    names = []

    for candidates in CANDIDATES.values():

        for name in candidates:

            if name not in names:
                names.append(name)

    return names


def pick_params(raw):

    result = {}

    for target, names in CANDIDATES.items():

        for name in names:

            if name not in raw:
                continue

            value = raw[name]

            if target == "option_type":

                if isinstance(value, str) and value.lower() in ("call", "put"):

                    result[target] = value.lower()
                    break

            elif isinstance(value, (int, float)) and not isinstance(value, bool):

                result[target] = value
                break

    if "style_option" in raw:

        result["american"] = (
            raw["style_option"] == "americaine"
        )

    return result


def prefill_from_active_option(env, res, fields_list):

    ctx = env.context

    if ctx.get("active_model") != "cours.option":
        return res

    if not ctx.get("active_id"):
        return res

    record = env["cours.option"].browse(ctx["active_id"]).exists()

    if not record:
        return res

    names = candidate_names() + ["style_option"]

    raw = {
        name: record[name]
        for name in names
        if name in record._fields
    }

    for key, value in pick_params(raw).items():

        if key in fields_list:
            res[key] = value

    return res
