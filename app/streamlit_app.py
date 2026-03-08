import streamlit as st
import pandas as pd
import altair as alt
import json
import numpy as np
import streamlit.components.v1 as components
import copy
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"

alt.data_transformers.disable_max_rows()

st.set_page_config(page_title="Airbnb Beyond the Urban Core", layout="wide")

# -----------------------------
# Data loading (cached)
# -----------------------------
@st.cache_data
def load_listings():
    chicago = pd.read_csv(DATA_DIR / "chicago_listings.csv")
    boston = pd.read_csv(DATA_DIR / "boston_listings.csv")
    seattle = pd.read_csv(DATA_DIR / "seattle_listings.csv")

    chicago["city"] = "Chicago"
    boston["city"] = "Boston"
    seattle["city"] = "Seattle"

    for df in (chicago, boston, seattle):
        if "neighbourhood_group" in df.columns:
            df.drop(columns=["neighbourhood_group"], inplace=True)

        df["price"] = pd.to_numeric(df["price"], errors="coerce")
        df.dropna(subset=["neighbourhood", "price"], inplace=True)

    return pd.concat([chicago, boston, seattle], ignore_index=True)


@st.cache_data
def load_geojson():
    with open(DATA_DIR / "chicago_neighbourhoods.geojson") as f:
        chicago_geo = json.load(f)
    with open(DATA_DIR / "boston_neighbourhoods.geojson") as f:
        boston_geo = json.load(f)
    with open(DATA_DIR / "seattle_neighbourhoods.geojson") as f:
        seattle_geo = json.load(f)

    return {"Chicago": chicago_geo, "Boston": boston_geo, "Seattle": seattle_geo}


airbnb_all = load_listings()
geo_by_city = load_geojson()

# -----------------------------
# Sidebar controls (MUST come before derived tables that use them)
# -----------------------------
st.sidebar.header("Explore")
city = st.sidebar.selectbox("City", ["Boston", "Chicago", "Seattle"], index=1)
metric = st.sidebar.radio("Metric", ["listings", "median_price", "mean_availability"], index=0)
bin_width_km = st.sidebar.selectbox("Distance bin width (km)", [1, 2, 3, 5], index=1)
top_k = st.sidebar.slider("Top neighborhoods to show", 10, 30, 20, 5)

# -----------------------------
# Helper: Haversine distance (km)
# -----------------------------
def haversine(lat1, lon1, lat2, lon2):
    R = 6371  # km
    phi1 = np.radians(lat1)
    phi2 = np.radians(lat2)
    dphi = np.radians(lat2 - lat1)
    dlambda = np.radians(lon2 - lon1)

    a = np.sin(dphi / 2.0) ** 2 + np.cos(phi1) * np.cos(phi2) * np.sin(dlambda / 2.0) ** 2
    return 2 * R * np.arcsin(np.sqrt(a))

# -----------------------------
# Helper: Chloropleth map
# -----------------------------

def make_choropleth_map(neighborhood_summary, city, city_geo, value_col, title, scheme="blues", width=700, height=450):
    city_summary = neighborhood_summary.query("city == @city").copy()

    # map from neighbourhood -> metric(s)
    lookup = (
        city_summary
        .assign(neigh_key=city_summary["neighbourhood"].astype(str).str.strip().str.lower())
        .set_index("neigh_key")[[value_col, "area_type"]]
        .to_dict(orient="index")
    )

    geo_joined = copy.deepcopy(city_geo)

    for f in geo_joined["features"]:
        props = f.get("properties", {})
        n_raw = props.get("neighbourhood")
        n = str(n_raw).strip().lower() if n_raw is not None else None
        metrics = lookup.get(n)

        # keep original name for tooltips + matching
        f["neighbourhood"] = props.get("neighbourhood")

        # flatten metrics to top-level (IMPORTANT)
        f[value_col] = metrics[value_col] if metrics else None
        f["area_type"] = metrics["area_type"] if metrics else None

    chart = (
        alt.Chart(alt.Data(values=geo_joined["features"])) 
        .mark_geoshape(stroke="white", strokeWidth=0.4)
        .encode(
            color=alt.Color(
                f"{value_col}:Q",
                title=title,
                scale=alt.Scale(zero=False, scheme=scheme),
                legend=alt.Legend(
                    orient="right",
                    title=title,
                    gradientLength=250
                )   
            ),
            tooltip=[
                alt.Tooltip("neighbourhood:N", title="Neighborhood"),
                alt.Tooltip("area_type:N", title="Area type"),
                alt.Tooltip(f"{value_col}:Q", title=title, format=",.0f"),
            ],
        )
        .project(type="mercator")
        .properties(width=width, height=height)
    )

    return chart
# -----------------------------
# Derived tables (depend on bin_width_km, so come after sidebar)
# -----------------------------
@st.cache_data
def build_neighborhood_summary(_airbnb_all: pd.DataFrame):
    neighborhood_summary = (
        _airbnb_all
        .groupby(["city", "neighbourhood"])
        .agg(
            median_price=("price", "median"),
            mean_availability=("availability_365", "mean"),
            listing_count=("id", "count"),
            lat_mean=("latitude", "mean"),
            lon_mean=("longitude", "mean"),

            entire_home_share=("room_type", lambda s: (s == "Entire home/apt").mean()),
        )
        .reset_index()
        )

    city_centers = (
        _airbnb_all
        .groupby("city")
        .agg(center_lat=("latitude", "mean"), center_lon=("longitude", "mean"))
        .reset_index()
    )

    neighborhood_summary = neighborhood_summary.merge(city_centers, on="city", how="left")

    neighborhood_summary["dist_to_center_km"] = haversine(
        neighborhood_summary["lat_mean"],
        neighborhood_summary["lon_mean"],
        neighborhood_summary["center_lat"],
        neighborhood_summary["center_lon"]
    )

    # urban core = closest 25% of neighborhoods within each city
    neighborhood_summary["distance_rank"] = (
        neighborhood_summary.groupby("city")["dist_to_center_km"].rank(method="first")
    )
    neighborhood_summary["neighborhood_count"] = (
        neighborhood_summary.groupby("city")["neighbourhood"].transform("count")
    )
    neighborhood_summary["area_type"] = np.where(
        neighborhood_summary["distance_rank"] <= 0.25 * neighborhood_summary["neighborhood_count"],
        "Urban Core",
        "Residential"
    )

    return neighborhood_summary


@st.cache_data
def build_distance_profile(_neighborhood_summary: pd.DataFrame, _bin_width_km: int):
    ns = _neighborhood_summary.copy()
    ns["dist_bin_km"] = ((ns["dist_to_center_km"] // _bin_width_km) * _bin_width_km).astype(int)

    distance_profile = (
        ns
        .groupby(["city", "dist_bin_km"])
        .agg(
            listings=("listing_count", "sum"),
            median_price=("median_price", "mean"),
            mean_availability=("mean_availability", "mean"),
            neighborhoods=("neighbourhood", "count"),
        )
        .reset_index()
        .sort_values(["city", "dist_bin_km"])
    )
    return ns, distance_profile


neighborhood_summary = build_neighborhood_summary(airbnb_all)
neighborhood_summary_binned, distance_profile = build_distance_profile(neighborhood_summary, bin_width_km)

# -----------------------------
# Attach area_type to each listing (for listing-weighted summaries)
# -----------------------------
@st.cache_data
def attach_area_type_to_listings(_airbnb_all: pd.DataFrame, _neighborhood_summary: pd.DataFrame):
    return _airbnb_all.merge(
        _neighborhood_summary[["city", "neighbourhood", "area_type"]],
        on=["city", "neighbourhood"],
        how="left"
    )

airbnb_with_area = attach_area_type_to_listings(airbnb_all, neighborhood_summary)

# -----------------------------
# Page header + tabs
# -----------------------------
st.title("Airbnb Beyond the Urban Core")
st.caption("A narrative comparison of Chicago, Boston, and Seattle")
st.caption("Using Inside Airbnb listing data from September 2025")

col1, col2, col3 = st.columns(3)

with col1:
    st.metric("Airbnb listings analyzed", f"{len(airbnb_all):,}")

with col2:
    st.metric("Neighborhoods covered", f"{neighborhood_summary[['city', 'neighbourhood']].drop_duplicates().shape[0]:,}")

with col3:
    st.metric("Cities in the comparison", f"{airbnb_all['city'].nunique()}")

tab_story, tab_explore, tab_methods, tab_sources, tab_appendix = st.tabs(
    ["Story", "Explore", "Methods", "Sources", "Appendix"]
)

with tab_story:
    st.subheader("Has Airbnb expanded beyond the urban core?")
    st.markdown(
"""
Airbnb began in 2008 as a simple way for people to rent out spare space in their homes. Over the past decade, however, the platform has expanded rapidly and become a major part of the short-term rental market in cities around the world.

This expansion has raised an important question for urban housing markets. Critics argue that short-term rentals may reduce long-term housing supply, particularly if listings spread beyond tourism-oriented downtown districts into residential neighborhoods.

Cities such as **Chicago, Boston, and Seattle** are central to these debates. All three are major tourism destinations while also facing housing affordability pressures and active policy discussions around short-term rental regulation.

Our project asks: **Has Airbnb activity in Chicago, Boston, and Seattle expanded beyond central urban cores into residential neighborhoods, and what does that imply for pricing and commercialization?**

Rather than assuming Airbnb is purely a tourism platform or purely a housing disruption, we examine its **spatial structure**. By measuring distance from each city’s center, we analyze how listing supply, pricing, and availability change across urban space.
"""
    )

    # -----------------------------
    # What we find
    # -----------------------------

    st.markdown("### What we find")
    st.markdown(
    """
    Our analysis reveals several consistent patterns across the three cities:

    - Airbnb activity persists well beyond the urban core, indicating that the platform’s footprint extends into residential neighborhoods rather than remaining concentrated in central areas.
    - Residential neighborhoods account for a substantial share of listings, suggesting that short-term rental supply is not limited to the urban core.
    - High availability levels suggest a degree of professional hosting, where listings are available for much of the year rather than only occasionally rented.
    - The spatial structure differs across Chicago, Boston, and Seattle, implying that local housing markets and regulations shape how Airbnb expands across urban space.
    """
    )

    st.markdown("---")

    st.subheader("How Airbnb listing activity changes with distance from the city center")

    st.write(
    """
    We measure distance from each city's geographic center and group neighborhoods into 
    distance bands. If Airbnb activity were confined to the urban core, we would expect 
    listing counts to drop sharply with distance.

    This chart focuses on listing supply as the clearest indicator of Airbnb’s geographic footprint.
    """
    )

    story_metric = "listings"
    city_profile = distance_profile[distance_profile["city"] == city]

    y_title_map = {
        "listings": "Total Listings",
        "median_price": "Average Neighborhood Median Price (USD)",
        "mean_availability": "Average Availability (Days per Year)"
    }

    distance_chart = (
        alt.Chart(city_profile)
        .mark_line(point=True)
        .encode(
            x=alt.X("dist_bin_km:Q", title="Distance from City Center (km)"),
            y=alt.Y("listings:Q", title="Total Listings"),
            tooltip=[
                alt.Tooltip("dist_bin_km:Q", title="Distance (km)"),
                alt.Tooltip("listings:Q", title="Listings", format=",.0f"),
                alt.Tooltip("median_price:Q", title="Median price (USD)", format=".0f"),
                alt.Tooltip("mean_availability:Q", title="Avg availability", format=".0f"),
                alt.Tooltip("neighborhoods:Q", title="# Neighborhoods"),
            ],
        )
        .properties(height=400)
    )

    st.altair_chart(distance_chart.properties(width=800, height=400))

    st.info(
"""
**Key takeaway:** In all three cities, Airbnb listings remain present well beyond the closest neighborhoods to the city center. 
While supply is highest in the urban core, listings continue across multiple distance bands, indicating that Airbnb activity 
extends into residential areas rather than remaining confined to downtown tourism districts.
"""
    )
    
    st.caption("Each point shows the total number of Airbnb listings in neighborhoods within a distance band from the city center, allowing us to see how far listing activity extends beyond the urban core.")
    st.markdown("### Analysis")

    st.markdown(
    """
    If Airbnb activity were concentrated only in the urban core, we would expect the number of listings to drop sharply as distance from the city center increases. Instead, the data show that listings remain present well beyond the closest neighborhoods in all three cities.

    Listing density is highest near the center but declines gradually rather than immediately. Chicago shows the widest geographic spread, with listings appearing across many distance bands. Boston declines more quickly after the first few kilometers, while Seattle maintains a moderate level of listings farther from the center.

    Pricing patterns vary across cities. In Boston, prices decrease steadily as distance increases, suggesting a stronger premium for central locations. Chicago and Seattle show flatter pricing gradients, where prices stabilize or fluctuate outside the center rather than continuing to decline.

    Availability remains consistently high across distance bands, often above 200 days per year. This suggests that many listings are available for much of the year rather than being rented only occasionally, consistent with more continuous short-term rental activity.
    """
    )

    st.divider()

    # -----------------------------
    # Numbers behind the chart (selected city)
    # -----------------------------
    st.markdown("### Numbers behind the chart (core vs residential)")

    ns_city = neighborhood_summary[neighborhood_summary["city"] == city].copy()
    la_city = airbnb_with_area[airbnb_with_area["city"] == city].copy()

    # listing-weighted shares
    listing_shares = (
        la_city
        .groupby("area_type")
        .agg(listings=("id", "count"))
        .reset_index()
    )
    listing_shares["share_of_listings"] = listing_shares["listings"] / listing_shares["listings"].sum()

    # neighborhood-level medians/means by area_type
    area_stats = (
        ns_city
        .groupby("area_type")
        .agg(
            neighborhoods=("neighbourhood", "count"),
            median_price=("median_price", "median"),
            mean_availability=("mean_availability", "mean"),
            entire_home_share=("entire_home_share", "mean"),
            total_listings=("listing_count", "sum")
        )
        .reset_index()
    )

    summary = area_stats.merge(listing_shares[["area_type", "share_of_listings"]], on="area_type", how="left")

    # formatting for display
    summary_display = summary.copy()
    summary_display["share_of_listings"] = (summary_display["share_of_listings"] * 100).round(1)
    summary_display["median_price"] = summary_display["median_price"].round(0)
    summary_display["mean_availability"] = summary_display["mean_availability"].round(0)
    summary_display["entire_home_share"] = (summary_display["entire_home_share"] * 100).round(1)

    summary_display = summary_display.rename(columns={
        "area_type": "Area type",
        "neighborhoods": "# Neighborhoods",
        "total_listings": "Total listings (neighborhood sum)",
        "share_of_listings": "% of listings (listing-weighted)",
        "median_price": "Median price (USD)",
        "mean_availability": "Avg availability (days/yr)",
        "entire_home_share": "Entire-home share (%)"
    })

    st.dataframe(
        summary_display[[
            "Area type",
            "# Neighborhoods",
            "% of listings (listing-weighted)",
            "Median price (USD)",
            "Avg availability (days/yr)",
            "Entire-home share (%)"
        ]],
        use_container_width=True
    )

    st.caption(
        f"In {city}, although only 25% of neighborhoods are classified as Urban Core, "
        "they account for a disproportionately large share of total listings."
    )

    st.markdown("### Cross-city comparison: where listings are located")

    # Build listing-weighted share table across all cities
    cross_city_parts = []
    for c in ["Chicago", "Boston", "Seattle"]:
        la_city = airbnb_with_area[airbnb_with_area["city"] == c].copy()

        city_share = (
            la_city.groupby("area_type")
            .agg(listings=("id", "count"))
            .reset_index()
        )
        city_share["share_of_listings"] = city_share["listings"] / city_share["listings"].sum()
        city_share["city"] = c
        cross_city_parts.append(city_share)

    cross_city_shares = pd.concat(cross_city_parts, ignore_index=True)
    cross_city_shares["share_pct"] = cross_city_shares["share_of_listings"] * 100

    cross_city_chart = (
        alt.Chart(cross_city_shares)
        .mark_bar()
        .encode(
            x=alt.X("city:N", title="City"),
            xOffset="area_type:N",
            y=alt.Y("share_pct:Q", title="% of listings"),
            color=alt.Color("area_type:N", title="Area type"),
            tooltip=[
                alt.Tooltip("city:N", title="City"),
                alt.Tooltip("area_type:N", title="Area type"),
                alt.Tooltip("share_pct:Q", title="% of listings", format=".1f")
            ]
        )
        .properties(height=350)
    )

    st.altair_chart(cross_city_chart, use_container_width=True)

    st.caption(
        "This chart compares the share of Airbnb listings located in Urban Core versus Residential neighborhoods across all three cities. It highlights that Airbnb remains concentrated in the urban core in some cities more than others."
    )

    st.markdown("---")

    st.subheader("Why this matters")

    st.markdown(
        """
    If Airbnb were confined to central urban areas, its effects would likely be limited to tourism-oriented neighborhoods. However, sustained listing supply and pricing patterns beyond the urban core suggest that short-term rental activity extends into residential neighborhoods as well.

    This matters for:

    • **Housing affordability** — Expansion into residential areas may reduce long-term rental supply.  
    • **Neighborhood character** — High availability may indicate more professionalized hosting rather than occasional home sharing.  
    • **Urban policy** — Cities debating short-term rental regulation must understand whether Airbnb is primarily a tourism phenomenon or a broader residential housing issue.

    By comparing patterns across Chicago, Boston, and Seattle, this project highlights how Airbnb’s spatial footprint differs across cities and why understanding where listings operate within urban space is critical for evaluating housing policy.
    """
    )

    st.markdown("---")
    st.subheader("Conclusion")

    st.markdown(
        """
        Across Chicago, Boston, and Seattle, Airbnb activity is not strictly confined to the urban core (proxied by distance-to-center). 
        In several cases, listing density, pricing, and availability persist well beyond central districts,
        suggesting that short-term rental markets have become embedded within residential neighborhoods.

        The degree and structure of this expansion differ across cities, reflecting variation in density,
        tourism concentration, and local housing markets.  

        Taken together, these findings suggest that Airbnb's footprint is not merely a tourism story —
        it is increasingly a residential housing story.
        """
    )

with tab_explore:
    st.subheader("Explore which neighborhoods drive the pattern")
    st.write(
        """
        The chart above shows how Airbnb patterns change as we move away from the city center.
        Here, you can drill down into *which neighborhoods* are responsible for that pattern
        within a selected distance band.
        """
    )
    st.write(
        """
        While the Story tab summarizes how Airbnb activity changes with distance from the city center,
        the map below shows how those patterns appear spatially across neighborhoods.
        """
    )

    st.markdown("### Map: Where listings are concentrated")

    map_metric = st.radio(
        "Map metric",
        ["Listing density", "Average availability", "Median price"],
        horizontal=True,
    )

    map_config = {
        "Listing density": ("listing_count", "Listings", "blues"),
        "Average availability": ("mean_availability", "Avg availability (days/yr)", "greens"),
        "Median price": ("median_price", "Median price (USD)", "purples"),
    }

    value_col, title, scheme = map_config[map_metric]

    city_geo = geo_by_city[city]

    m = make_choropleth_map(
        neighborhood_summary=neighborhood_summary,
        city=city,
        city_geo=city_geo,
        value_col=value_col,
        title=title,
        scheme=scheme,
        width=750,
        height=450,
    )

    components.html(m.to_html(), height=500, scrolling=False)

    st.caption("Neighborhoods are colored by the selected metric. Hover for neighborhood name, area type (Urban Core vs Residential), and the value.")
    st.write("""
This map shows the spatial distribution of Airbnb listings across neighborhoods in the selected city.
Darker shading indicates neighborhoods with a higher number of listings. The map allows users to see
whether Airbnb activity remains concentrated near the city center or extends into surrounding residential areas.
""")
    
    st.markdown("---")

    st.markdown("### Which neighborhoods drive each distance band?")

    st.write(
"""
The map above shows where Airbnb activity is located across the city.  
This section drills down further to identify **which specific neighborhoods** 
are responsible for the patterns observed at different distances from the city center.

Select a distance band to see the neighborhoods with the highest listing supply,
availability, or pricing within that part of the city.
"""
    )

    ns_city = neighborhood_summary_binned[neighborhood_summary_binned["city"] == city].copy()

    dist_bins = sorted(ns_city["dist_bin_km"].dropna().unique().tolist())
    selected_bin = st.selectbox(
        "Select a distance band (km from city center)",
        dist_bins,
        index=0
    )

    ns_band = ns_city[ns_city["dist_bin_km"] == selected_bin].copy()

    rank_metric = st.radio(
        "Rank neighborhoods by",
        ["listing_count", "mean_availability", "median_price"],
        index=0,
        horizontal=True
    )

    ns_top = ns_band.sort_values(rank_metric, ascending=False).head(top_k)

    bar = (
        alt.Chart(ns_top)
        .mark_bar()
        .encode(
            y=alt.Y("neighbourhood:N", sort='-x', title=None),
            x=alt.X(f"{rank_metric}:Q", title=rank_metric.replace("_", " ").title()),
            color=alt.Color("area_type:N", title="Area type"),
            tooltip=[
                alt.Tooltip("neighbourhood:N", title="Neighborhood"),
                alt.Tooltip("area_type:N", title="Area type"),
                alt.Tooltip("dist_to_center_km:Q", title="Dist to center (km)", format=".1f"),
                alt.Tooltip("listing_count:Q", title="Listings", format=",.0f"),
                alt.Tooltip("median_price:Q", title="Median price (USD)", format=".0f"),
                alt.Tooltip("mean_availability:Q", title="Avg availability", format=".0f"),
            ]
        )
        .properties(height=450)
    )

    st.altair_chart(bar, use_container_width=True)

    st.markdown("### Quick read")
    core_share = (ns_band["area_type"] == "Urban Core").mean()
    st.write(
        f"""
        In this {selected_bin} km distance band, about **{core_share:.0%}** of neighborhoods are labeled
        Urban Core (based on the closest 25% definition). Use the ranking toggle above to see whether
        the neighborhoods driving supply or high availability are mostly in the core or extend into
        residential areas.
        """
    )

    with st.expander("Show the underlying neighborhood table for this distance band"):
        show_cols = ["neighbourhood", "area_type", "dist_to_center_km", "listing_count", "median_price", "mean_availability"]
        st.dataframe(
            ns_band[show_cols].sort_values("listing_count", ascending=False),
            use_container_width=True
        )

with tab_methods:

    st.subheader("Data")

    st.markdown(
    """
This analysis uses publicly available Airbnb listing data obtained from the **Inside Airbnb** project, a research initiative that compiles and standardizes listing-level data scraped directly from Airbnb’s website. The datasets represent snapshots of active listings collected on **September 22, 23, and 25, 2025**, for Chicago, Boston, and Seattle respectively.

Because the scrape dates are only a few days apart, the data provide a consistent cross-sectional comparison across cities at approximately the same point in time. Each observation in the raw dataset corresponds to an individual Airbnb listing.

**Key variables used in this analysis include:**

• **Price** — Nightly listing price in U.S. dollars  
• **availability_365** — Number of days in the upcoming year that the listing is available for booking  
• **Neighbourhood** — Administrative neighborhood designation  
• **Geographic coordinates** — Latitude and longitude for each listing  

Neighborhood assignments are taken directly from the **neighbourhood field** provided in the Inside Airbnb dataset.

While listing-level data provides granular detail, variation across individual properties can obscure broader spatial patterns. To better examine structural differences across urban areas, listings were aggregated to the **neighborhood level**.

For each neighborhood in each city we computed:

• Median nightly price  
• Mean annual availability (used as a proxy for the intensity of short-term rental activity)  
• Total number of listings (listing density)

Aggregating at the neighborhood scale aligns with the geographic units commonly used in urban policy discussions and allows for meaningful spatial comparison across cities with different numbers of listings and neighborhood boundaries.
"""
)
    
    st.markdown("#### Example listing-level data")

    st.write(
    """
    Each row in the raw dataset represents an individual Airbnb listing.
    The analysis aggregates these listings to the neighborhood level, but
    the table below shows a sample of the cleaned listing-level dataset.
    """
    )

    with st.expander("Preview cleaned dataset"):
        st.dataframe(
            airbnb_all[
                [
                    "city",
                    "neighbourhood",
                    "price",
                    "availability_365",
                    "room_type",
                    "latitude",
                    "longitude"
                ]
            ].head(10)
        )

    st.subheader("Methods and definitions")

    st.markdown(
    """
**Unit of analysis**

Neighborhoods within each city.

**Distance to city center**

A city “center” is computed as the **mean latitude and longitude of all listings within each city dataset**.  
Each neighborhood’s distance from this center is estimated using the **average latitude and longitude of listings in that neighborhood** and the **haversine formula**, which calculates geographic distance in kilometers.

**Urban Core vs Residential**

Within each city, neighborhoods are ranked by distance from the city center. The **Urban Core** is defined as the **closest 25% of neighborhoods**, while the remaining **75% are labeled Residential**.

**Why availability matters**

The variable **availability_365** is used as a proxy for the intensity of short-term rental activity. Higher values indicate that listings are available for booking for a larger portion of the year, suggesting more continuous short-term rental use rather than occasional hosting.

**Distance bands**

Neighborhoods are grouped into **distance bands** based on the sidebar selection (default: **2 km**). These bins allow us to examine how listing supply, pricing, and availability change as distance from the city center increases.

**Caveat**

These definitions approximate “city center” and “urban core” using geographic distance rather than external tourism or economic indicators. This approach provides a **consistent and comparable spatial framework across cities**.
"""
)

    st.subheader("Ethical Concerns")

    st.markdown(
    """
The dataset used in this project consists of publicly available Airbnb listing data compiled by the **Inside Airbnb** project. Although listings may contain some host information, our analysis aggregates the data at the **neighborhood level** and does not examine or report information about individual hosts.

This aggregation helps protect individual privacy while still allowing us to analyze broader spatial patterns in Airbnb activity.
"""
)

    st.subheader("Limitations")

    st.markdown(
    """
This dataset represents a **cross-sectional snapshot** of Airbnb listings rather than a time series. As a result, the analysis focuses on spatial variation in Airbnb activity across neighborhoods rather than changes over time.

Because the analysis is **descriptive**, it does not identify causal relationships between Airbnb activity and housing outcomes. Future research using longitudinal data could examine how Airbnb expansion evolves and how regulatory policies affect these patterns.

All data processing and visualization were performed in **Python using Pandas, NumPy, Altair, and Streamlit**.
"""
)

with tab_sources:
    st.subheader("Data sources and context")

    st.markdown(
        """
        **Listings data:**  
        Airbnb listing data were obtained from the **Inside Airbnb** project, which collects
        and publishes publicly available Airbnb listing data for research and transparency.

        Inside Airbnb — http://insideairbnb.com/get-the-data.html

        The datasets represent cross-sectional snapshots of active Airbnb listings collected on:

        • September 22, 2025 — Chicago  
        • September 23, 2025 — Boston  
        • September 25, 2025 — Seattle  

        **Neighborhood boundaries:**  
        City-level neighborhood GeoJSON boundary files were used to maintain consistent neighborhood definitions.

        **Important note on comparability:**  
        Listing counts differ across city datasets, which may affect statistical stability.  
        Patterns should be interpreted comparatively rather than as absolute measures of market size.
        """
    )

    st.markdown("### Background and policy context")

    st.markdown(
"""
The following sources were used for contextual background on Airbnb and housing policy
discussions in the cities examined in this project.

- **Encyclopaedia Britannica — Airbnb overview**  
  https://www.britannica.com/money/Airbnb

- **The Seattle Times — Olympia is leading Washington housing policy that isn’t sitting right in Seattle**  
  https://www.seattletimes.com/seattle-news/politics/olympia-is-leading-was-housing-policy-that-isnt-sitting-right-in-seattle/

- **The Seattle Times — Debate over taxing short-term rentals rages in Washington**  
  https://www.seattletimes.com/business/real-estate/debate-over-taxing-short-term-rentals-rages-in-washington/

- **Crain’s Chicago Business — Granny flats debate highlights Chicago’s affordable housing gap**  
  https://www.chicagobusiness.com/opinion/granny-flats-debate-highlights-affordable-housing-gap-chicago-letter

- **AEI Housing Center — Boston’s housing supply challenges**  
  https://www.aei.org/housing-center/bostons-backward-housing-policy-more-demand-will-only-exacerbate-the-supply-crisis/
"""
    )

with tab_appendix:
    st.subheader("Appendix: Cross-city summary tables and charts")

    st.markdown(
        """
        This appendix includes additional cross-city summary tables and charts that support the main findings presented in the Story tab.
        """
    )

    # -----------------------------
    # A) Core vs Residential comparison across cities (one table)
    # -----------------------------
    st.markdown("### A. Core vs Residential summary (all cities)")

    summaries = []
    for c in ["Chicago", "Boston", "Seattle"]:
        ns_city = neighborhood_summary[neighborhood_summary["city"] == c].copy()
        la_city = airbnb_with_area[airbnb_with_area["city"] == c].copy()

        listing_shares = (
            la_city.groupby("area_type")
            .agg(listings=("id", "count"))
            .reset_index()
        )
        listing_shares["share_of_listings"] = listing_shares["listings"] / listing_shares["listings"].sum()

        area_stats = (
            ns_city.groupby("area_type")
            .agg(
                neighborhoods=("neighbourhood", "count"),
                median_price=("median_price", "median"),
                mean_availability=("mean_availability", "mean"),
                entire_home_share=("entire_home_share", "mean"),
                total_listings=("listing_count", "sum")
            )
            .reset_index()
        )

        summary = area_stats.merge(
            listing_shares[["area_type", "share_of_listings"]],
            on="area_type",
            how="left"
        )
        summary["city"] = c
        summaries.append(summary)

    all_summary = pd.concat(summaries, ignore_index=True)

    all_summary_display = all_summary.copy()
    all_summary_display["share_of_listings"] = (all_summary_display["share_of_listings"] * 100).round(1)
    all_summary_display["median_price"] = all_summary_display["median_price"].round(0)
    all_summary_display["mean_availability"] = all_summary_display["mean_availability"].round(0)
    all_summary_display["entire_home_share"] = (all_summary_display["entire_home_share"] * 100).round(1)

    all_summary_display = all_summary_display.rename(columns={
        "city": "City",
        "area_type": "Area type",
        "neighborhoods": "# Neighborhoods",
        "share_of_listings": "% of listings (listing-weighted)",
        "median_price": "Median price (USD)",
        "mean_availability": "Avg availability (days/yr)",
        "entire_home_share": "Entire-home share (%)"
    })

    st.dataframe(
        all_summary_display[[
            "City",
            "Area type",
            "# Neighborhoods",
            "% of listings (listing-weighted)",
            "Median price (USD)",
            "Avg availability (days/yr)",
            "Entire-home share (%)"
        ]].sort_values(["City", "Area type"]),
        use_container_width=True
    )

    st.divider()

    # -----------------------------
    # B) Distance gradient charts for ALL cities (facet)
    # -----------------------------
    st.markdown("### B. Distance gradients (all cities)")

    metric_choice = st.radio(
        "Choose metric to plot across cities",
        ["listings", "median_price", "mean_availability"],
        horizontal=True,
        index=0
    )

    y_title_map = {
        "listings": "Total Listings",
        "median_price": "Average Neighborhood Median Price (USD)",
        "mean_availability": "Average Availability (Days per Year)"
    }

    # Faceted chart: one panel per city
    chart_all = (
        alt.Chart(distance_profile)
        .mark_line(point=True)
        .encode(
            x=alt.X("dist_bin_km:Q", title="Distance from City Center (km)"),
            y=alt.Y(f"{metric_choice}:Q", title=y_title_map[metric_choice]),
            color=alt.Color("city:N", title="City"),
            tooltip=[
                alt.Tooltip("city:N", title="City"),
                alt.Tooltip("dist_bin_km:Q", title="Distance (km)"),
                alt.Tooltip("listings:Q"),
                alt.Tooltip("median_price:Q", format=".0f"),
                alt.Tooltip("mean_availability:Q", format=".0f"),
                alt.Tooltip("neighborhoods:Q", title="# Neighborhoods"),
            ],
        )
        .properties(height=350)
    )

    st.altair_chart(chart_all, use_container_width=True)

    st.divider()

    # -----------------------------
    # C) Show the numbers behind the distance chart (table)
    # -----------------------------
    with st.expander("C. Numbers behind the distance gradients"):
        st.dataframe(
            distance_profile.sort_values(["city", "dist_bin_km"]),
            use_container_width=True
        )

    st.caption(
        "These summaries are included for transparency and cross-city comparison beyond the main narrative visualizations."
    )