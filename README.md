# Weather radar

A five-minute AccuWeather MinuteCast logger for one location. Requires Python 3.9+ with Jerusalem time zone data and a MinuteCast-enabled key. Save coordinates locally in `.location.json` as a JSON object with numeric `latitude` and `longitude` fields. The client sends coordinates rounded to three decimals to AccuWeather.

Set the ACCUWEATHER_API_KEY environment variable, or use Keychain Access on macOS to add a password item named weather-radar-accuweather.

    uv run rain.py
    uv run rain.py --checks 1
    uv run rain.py --observe rain
    uv run rain.py --observe dry

The default session makes 12 checks five minutes apart. Press Ctrl-C to end early. Use a second terminal for observations. Each line prints to the terminal and appends to rain.log beside the script. Times use Asia/Jerusalem. Forecast columns correspond to minutes from the request. Missing intervals read unknown. Forecasts come from [AccuWeather](https://www.accuweather.com/). The [MinuteCast trial](https://developer.accuweather.com/faq) allows 50 requests per day across sessions.
