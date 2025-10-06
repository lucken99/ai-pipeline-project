"""
Weather API integration module
Handles fetching real-time weather data from OpenWeatherMap API
"""

import requests
from typing import Dict, Optional
import logging
from src.config import Config

logger = logging.getLogger(__name__)

class WeatherAPIError(Exception):
    """Custom exception for Weather API errors"""
    pass

class WeatherAPI:
    """Handler for OpenWeatherMap API interactions"""

    def __init__(self, api_key: Optional[str] = None):
        """
        Initialize Weather API handler
        Args:
            api_key: OpenWeatherMap API key (default to config.OPENWEATHER_API_key)
        """
        self.api_key = api_key or Config.OPENWEATHER_API_KEY
        self.base_url = Config.WEATHER_API_BASE_URL
        self.units = Config.WEATHER_UNITS

        if not self.api_key:
            raise ValueError("OpenWeatherMap API key is required")

    def get_weather(self, city: str) -> Dict:
        """
        Fetch current weather data for a city
        Args:
            city: City name (e.g., "London", "New York", "Delhi")
        Returns:
            Dictionary containing weather information
        Raises:
            WeatherAPIError: if API request fails
        """

        try:
            params = {
                "q": city,
                "appid": self.api_key,
                "units": self.units
            }

            logger.info(f"Fetching weather data for {city}")
            response = requests.get(self.base_url, params=params, timeout=10)
            response.raise_for_status()

            data = response.json()
            return self._parse_weather_data(data)

        except requests.exceptions.HTTPError as e:
            if response.status_code == 404:
                raise WeatherAPIError(f"City '{city}' not found")
            elif response.status_code == 401:
                raise WeatherAPIError("Invalid API key")
            else:
                raise WeatherAPIError(f"HTTP error occured: {e}")
        except requests.exceptions.RequestException as e:
            raise WeatherAPIError(f"Failed to fetch weather data: {e}")

        except Exception as e:
            raise WeatherAPIError(f"Unexpected error: {e}")

    def _parse_weather_data(self, data: Dict) -> Dict:
        """
        Parse and structure weather data
        Args:
            data: Raw API response

        Returns:
            Structured weather information
        """

        try:
            return {
                "city": data["name"],
                "country": data["sys"]["country"],
                "temperature": data["main"]["temp"],
                "feels_like": data["main"]["feels_like"],
                "humidity": data["main"]["humidity"],
                "pressure": data["main"]["pressure"],
                "description": data["weather"][0]["description"],
                "wind_speed": data["wind"]["speed"],
                "clouds": data["clouds"]["all"],
                "timestamp": data["dt"]
            }
        except KeyError as e:
            raise WeatherAPIError(f"Failed to parse weather data: missing key {e}")


    def format_weather_summary(self, weather_data: Dict) -> str:
        """
        Format weather data into a human-readable summary

        Args:
            weather_data: Parsed weather data

        Returns:
            Formatted weather summary string
        """
        return (
            f"Weather in {weather_data['city']}, {weather_data['country']}:\n"
            f"Temperature: {weather_data['temperature']}°C "
            f"(feels like {weather_data['feels_like']}°C)\n"
            f"Conditions: {weather_data['description'].capitalize()}\n"
            f"Humidity: {weather_data['humidity']}%\n"
            f"Wind Speed: {weather_data['wind_speed']} m/s\n"
            f"Cloud Coverage: {weather_data['clouds']}%"
        )

# Convenience function for quick usage
def get_weather_for_city(city: str) -> Dict:
    """
    Convenience function to get weather data

    Args:
        city: City name

    Returns:
        Weather data dictionary
    """

    api = WeatherAPI()
    return api.get_weather(city)