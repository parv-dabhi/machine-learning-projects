import pandas as pd
from pathlib import Path


def generate_business_insights():

    project_dir = Path(__file__).resolve().parent.parent
    report_path = project_dir / "reports" / "Customer_Risk_Analysis.csv"

    df = pd.read_csv(report_path)

    total_customers = len(df)

    risk_counts = df["Risk_Category"].value_counts()

    high_risk = risk_counts.get("High Risk", 0)
    medium_risk = risk_counts.get("Medium Risk", 0)
    low_risk = risk_counts.get("Low Risk", 0)

    high_risk_percentage = (high_risk / total_customers) * 100
    medium_risk_percentage = (medium_risk / total_customers) * 100
    low_risk_percentage = (low_risk / total_customers) * 100

    insights = [
        f"Total customers analyzed: {total_customers}",
        f"High risk customers: {high_risk} ({high_risk_percentage:.2f}%)",
        f"Medium risk customers: {medium_risk} ({medium_risk_percentage:.2f}%)",
        f"Low risk customers: {low_risk} ({low_risk_percentage:.2f}%)",
        "",
        "Business Recommendations:",
        "1. Review high-risk cases for additional assessment.",
        "2. Monitor medium-risk customers regularly.",
        "3. Maintain routine monitoring for low-risk customers.",
        "4. Validate model predictions before making credit decisions."
    ]

    output_path = project_dir / "reports" / "Business_Insights_Report.txt"

    with open(output_path, "w", encoding="utf-8") as file:
        file.write("\n".join(insights))

    print("\n".join(insights))
    print("\nBusiness insights report saved successfully!")


if __name__ == "__main__":
    generate_business_insights()