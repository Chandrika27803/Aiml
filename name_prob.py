"""
problem:
1) Input a name
2) Use probability of the name being Male/Female
3) Store the entered name in a data file with the Gender
4) Use pattern recognition to indentify the next user entered names
-------------------------------------------------------------------------
1.Ask the user to enter a name.
2.Clean the name (lowercase, trim spaces).
3.Check learned patterns (e.g., last-letter statistics) to compute probabilities for male, female, and common.
4.Pick the highest-probability label; if no strong signal, label as common.
5.Show the predicted label and its confidence to the user.
6.Ask the user to confirm the prediction.
7.If the user says correct, save the name with the predicted label to the data file.
8.If the user says incorrect, ask for the correct label and save the name with the correct label.
9.Update the pattern statistics (re-train or increment counts) using the new entry.
10.Repeat from step 1 for the next name — predictions improve over time as the data file grows.
 
"""

import os

DATA_FILE = "name_gender_data.txt"

def load_data():
    data = {}
    if not os.path.exists(DATA_FILE):
        return data

    with open(DATA_FILE, "r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            # Format: name,gender
            parts = line.split(",")
            if len(parts) == 2:
                name, gender = parts
                data[name] = gender
    return data
    
# Save updated data to text file
def save_data(data):
    with open(DATA_FILE, "w") as f:
        for name, gender in data.items():
            f.write(f"{name},{gender}\n")
            

