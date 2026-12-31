import pandas as pd
import pytest


@pytest.fixture
def raw():
    """Three normal listings and the kinds of bad rows found in the real file."""
    columns = [
        "Name", "Location", "Year", "Kilometers_Driven", "Fuel_Type", "Transmission", "Owner_Type",
        "Mileage", "Engine", "Power", "Seats", "New_Price", "Price",
    ]
    rows = [
        ["Maruti Wagon R LXI CNG", "Mumbai", 2010, 72000, "CNG", "Manual", "First",
         "26.6 km/kg", "998 CC", "58.16 bhp", 5, None, 1.75],
        ["Hyundai Creta 1.6 CRDi SX Option", "Pune", 2015, 41000, "Diesel", "Manual", "First",
         "19.67 kmpl", "1582 CC", "126.2 bhp", 5, None, 12.5],
        ["Honda Jazz V", "Chennai", 2011, 46000, "Petrol", "Manual", "First",
         "0.0 kmpl", "1199 CC", "null bhp", 0, "8.61 Lakh", 4.5],
        # The same car again, written with different capitals.
        ["HONDA Jazz V ", "Chennai", 2011, 46000, "Petrol", "Manual", "First",
         "0.0 kmpl", "1199 CC", "null bhp", 0, "8.61 Lakh", 4.5],
        # A typing error in the distance.
        ["BMW X5 xDrive 30d M Sport", "Chennai", 2017, 6500000, "Diesel", "Automatic", "First",
         "15.97 kmpl", "2993 CC", "258 bhp", 5, None, 65.0],
        # No price.
        ["Tata Nano Lx", "Delhi", 2012, 30000, "Petrol", "Manual", "First",
         "26.0 kmpl", "624 CC", "35 bhp", 4, None, None],
    ]
    return pd.DataFrame(rows, columns=columns)
