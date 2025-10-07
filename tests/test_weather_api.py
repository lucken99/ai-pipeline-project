"""
Unit tests for Weather API module
"""

import pytest
from unittest.mock import Mock, patch
from src.utils.weather_api import WeatherAPI, WeatherAPIError


class TestWeatherAPI:
    """Test suite for WeatherAPI class"""

    @pytest.fixture
    def weather_api(self):
        """Fixture to create WeatherAPI instance"""
        return WeatherAPI(api_key="test_api_key")

    @pytest.fixture
    def mock_weather_response(self):
        """Fixture for mock API response"""
        return {
            "name": "London",
            "sys": {"country": "GB"},
            "main": {
                "temp": 15.5,
                "feels_like": 14.2,
                "humidity": 72,
                "pressure": 1013
            },
            "weather": [{"description": "partly cloudy"}],
            "wind": {"speed": 3.5},
            "clouds": {"all": 40},
            "dt": 1609459200
        }

    def test_initialization(self):
        """Test WeatherAPI initialization"""
        api = WeatherAPI(api_key="test_key")
        assert api.api_key == "test_key"
        assert api.units == "metric"

    @patch('src.utils.weather_api.requests.get')
    def test_get_weather_success(self, mock_get, weather_api, mock_weather_response):
        """Test successful weather data retrieval"""
        mock_get.return_value.json.return_value = mock_weather_response
        mock_get.return_value.status_code = 200
        mock_get.return_value.raise_for_status = Mock()

        result = weather_api.get_weather("London")

        assert result["city"] == "London"
        assert result["country"] == "GB"
        assert result["temperature"] == 15.5
        assert result["humidity"] == 72

        mock_get.assert_called_once()

    @patch('src.utils.weather_api.requests.get')
    def test_get_weather_city_not_found(self, mock_get, weather_api):
        """Test weather query for non-existent city"""
        mock_get.return_value.status_code = 404
        mock_get.return_value.raise_for_status = Mock(
            side_effect=Exception("404 Not Found")
        )

        with pytest.raises(WeatherAPIError) as exc_info:
            weather_api.get_weather("NonExistentCity")

        assert "not found" in str(exc_info.value).lower()

    def test_parse_weather_data(self, weather_api, mock_weather_response):
        """Test parsing of weather data"""
        result = weather_api._parse_weather_data(mock_weather_response)

        assert result["city"] == "London"
        assert result["temperature"] == 15.5
        assert result["description"] == "partly cloudy"

    def test_parse_weather_data_missing_fields(self, weather_api):
        """Test parsing with missing required fields"""
        incomplete_data = {"name": "London"}

        with pytest.raises(WeatherAPIError):
            weather_api._parse_weather_data(incomplete_data)

    def test_format_weather_summary(self, weather_api):
        """Test weather summary formatting"""
        weather_data = {
            "city": "London",
            "country": "GB",
            "temperature": 15.5,
            "feels_like": 14.2,
            "description": "partly cloudy",
            "humidity": 72,
            "wind_speed": 3.5,
            "clouds": 40
        }

        summary = weather_api.format_weather_summary(weather_data)

        assert "London" in summary
        assert "15.5°C" in summary
        assert "partly cloudy" in summary.lower()
        assert "72%" in summary

if __name__ == "__main__":
    pytest.main([__file__, "-v"])