import pandas as pd
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

def pg1(file_name):
    df=pd.read_csv(file_name)
    
    age=df.groupby(['age']).name.count()
    loc=df.groupby(['location']).name.count()
    df['first_letter']=df['name'].str[0].str.lower()
    first_letter_count=df.groupby(['first_letter']).name.count()
    print("grouped by age")
    print(age) 
    print("grouped by location")
    print(loc)
    print("grouped by first letter of name")
    print(first_letter_count)


def main():
    f="loc.csv"
    pg1(f)
if __name__=="__main__":
    main()
