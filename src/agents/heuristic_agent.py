from geopy.distance import geodesic
from src.models import Transaction, UserProfile, Location
from typing import List

class HeuristicAgent:
    def __init__(self, locations: List[Location], users_by_biotag: dict):
        self.locations = locations
        self.users_by_biotag = users_by_biotag
        
        # Index locations by biotag for speed
        self.locs_by_biotag = {}
        for loc in locations:
            if loc.biotag not in self.locs_by_biotag:
                self.locs_by_biotag[loc.biotag] = []
            self.locs_by_biotag[loc.biotag].append(loc)
            
        for b in self.locs_by_biotag:
            self.locs_by_biotag[b].sort(key=lambda x: x.timestamp)
            
    def analyze_transaction(self, tx: Transaction) -> dict:
        biotag = tx.sender_id
        user = self.users_by_biotag.get(biotag)
        
        reasons = []
        is_fraud = False
        requires_deep_analysis = False
        
        if not user:
            return {"heuristics_flag": True, "reasons": ["Unknown sender ID"], "requires_llm": False}

        # Check 1: Unusually large transaction relative to salary
        # Assuming an average transaction shouldn't be > 10% of annual salary in a single go
        # unless it is a rent/mortgage payment.
        if tx.amount > user.salary * 0.15 and 'rent' not in tx.description.lower() and 'mortgage' not in tx.description.lower():
            reasons.append(f"Highly anomalous amount: {tx.amount} vs salary {user.salary}")
            requires_deep_analysis = True
        
        # Check 2: Physical Impossible Travel
        # If the transaction has a location, and the user's biotag says they are somewhere else
        if tx.location and tx.location.strip():
            try:
                lat, lng = map(float, tx.location.replace('(', '').replace(')', '').split(','))
                # Find the location of the user at the time of the transaction
                user_locs = self.locs_by_biotag.get(biotag, [])
                
                # Find closest location by time
                # For a heuristic, just grab the one right before the transaction
                previous_locs = [l for l in user_locs if l.timestamp <= tx.timestamp]
                if previous_locs:
                    last_loc = previous_locs[-1]
                    # Calculate distance
                    dist_km = geodesic((last_loc.lat, last_loc.lng), (lat, lng)).kilometers
                    
                    time_diff_hours = (tx.timestamp - last_loc.timestamp).total_seconds() / 3600.0
                    
                    if time_diff_hours > 0:
                        speed_kmh = dist_km / time_diff_hours
                        if speed_kmh > 1000: # Faster than a commercial jet
                            reasons.append(f"Impossible travel: {speed_kmh:.2f} km/h (Distance: {dist_km:.2f} km in {time_diff_hours:.2f} hrs)")
                            is_fraud = True
                    elif dist_km > 20: # Same time but far away
                        reasons.append(f"Impossible location: Transacting {dist_km:.2f} km away from physical body tag at the exact same time.")
                        is_fraud = True
            except ValueError:
                pass
                
        # Nighttime heuristics etc.
        hour = tx.timestamp.hour
        if (hour < 5 or hour > 23) and 'recurring' not in tx.description.lower() and 'subscription' not in tx.description.lower():
            reasons.append(f"Late night transaction: {hour}:00")
            requires_deep_analysis = True
            
        return {
            "heuristics_flag": is_fraud,
            "reasons": reasons,
            "requires_llm": requires_deep_analysis or len(reasons) > 0
        }
