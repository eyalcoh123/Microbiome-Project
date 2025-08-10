import pandas as pd
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
import seaborn as sns
import numpy as np
from scipy.spatial.distance import braycurtis
from sklearn.linear_model import LinearRegression
from scipy.stats import pearsonr
from skbio.diversity import beta_diversity
from skbio.stats.ordination import pcoa
from scipy.stats import pearsonr


pd.set_option('display.max_columns', None)
pd.set_option('display.max_rows', None)


def plot_samples_per_baboon(metadata_input):
    # Convert collection_date to datetime
    metadata_input['collection_date'] = pd.to_datetime(metadata_input['collection_date'])

    # Sort data by baboon_id and collection_date
    metadata_input = metadata_input.sort_values(by=['baboon_id', 'collection_date'])

    # Count the number of samples per baboon
    sample_counts = metadata_input.groupby('baboon_id').size().reset_index(name='sample_count')

    # Create a bar plot with custom colors
    plt.figure(figsize=(20, 8))
    palette = sns.color_palette("Dark2", len(sample_counts))  # Use a colorful palette
    plt.bar(range(1, len(sample_counts) + 1), sample_counts['sample_count'], color=palette)

    # Set the x-axis labels to numbers instead of baboon IDs
    plt.xticks(range(1, len(sample_counts) + 1), range(1, len(sample_counts) + 1), fontsize=10)
    plt.yticks(fontsize=16)
    plt.ylabel('Number of Samples', fontsize=18)
    plt.title('Number of Samples per Baboon', fontsize=18)
    plt.show()
    overall_average_samples = sample_counts['sample_count'].mean()
    overall_median = sample_counts['sample_count'].median()
    overall_std = sample_counts['sample_count'].std()
    min_samples_baboon = sample_counts.loc[sample_counts['sample_count'].idxmin()]
    max_samples_baboon = sample_counts.loc[sample_counts['sample_count'].idxmax()]

    print(f"Overall Average Number of Samples: {overall_average_samples}")
    print(f"Overall Median Number of Samples: {overall_median}")
    print(f"Overall Standard Deviation of Samples: {overall_std}")

    print(
        f"Baboon with Minimum Samples: {min_samples_baboon['baboon_id']} ({min_samples_baboon['sample_count']} samples)")
    print(
        f"Baboon with Maximum Samples: {max_samples_baboon['baboon_id']} ({max_samples_baboon['sample_count']} samples)")

    first_collection_date = metadata_input['collection_date'].min()
    last_collection_date = metadata_input['collection_date'].max()

    print(f"First Collection Date: {first_collection_date}")
    print(f"Last Collection Date: {last_collection_date}")


def time_difference_each_subject(metadata_input):
    # Convert collection_date to datetime
    metadata_input['collection_date'] = pd.to_datetime(metadata_input['collection_date'])

    # Extract year from collection_date
    metadata_input['year'] = metadata_input['collection_date'].dt.year

    # Sort data by baboon_id and collection_date
    metadata_input = metadata_input.sort_values(by=['baboon_id', 'collection_date'])

    # Compute time difference between consecutive samples for each baboon
    metadata_input['time_diff'] = metadata_input.groupby('baboon_id')['collection_date'].diff().dt.days

    # Compute the number of samples per year and the total days in each year
    yearly_stats = metadata_input.groupby(['baboon_id', 'year']).agg(
        num_samples=('time_diff', 'count'),
        total_days=('time_diff', 'sum')
    ).reset_index()

    # Calculate the average time difference per sample per year
    yearly_stats['average_days_per_sample'] = yearly_stats['total_days'] / yearly_stats['num_samples']

    # Plot the average time difference per year for each baboon
    plt.figure(figsize=(14, 8))
    for baboon_id in yearly_stats['baboon_id'].unique():  # Plot all baboons together
        # if baboon_id in baboon_lst:
        baboon_data = yearly_stats[yearly_stats['baboon_id'] == baboon_id]
        plt.scatter(baboon_data['year'], baboon_data['average_days_per_sample'], marker='o',
                    label=f'Baboon {baboon_id}')

    baboon_data = yearly_stats[yearly_stats['baboon_id'] == baboon_id]
    plt.scatter(baboon_data['year'], baboon_data['average_days_per_sample'], marker='o', label=f'Baboon {baboon_id}')
    plt.xlabel('Year')
    plt.ylabel('Average Days per Sample')
    plt.title('Average Time Difference Between Consecutive Samples per Year for each baboon')
    plt.legend(title='Baboon ID', bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.xticks(rotation=45, fontsize=18)
    plt.yticks(fontsize=18)
    plt.ylim(0, 450)
    plt.grid(True)
    plt.tight_layout()  # Adjust layout to make room for the legend
    plt.show()


def overall_average_time_difference(metadata_input):
    # Convert collection_date to datetime
    metadata_input['collection_date'] = pd.to_datetime(metadata_input['collection_date'])

    # Sort data by baboon_id and collection_date
    metadata_input = metadata_input.sort_values(by=['baboon_id', 'collection_date'])

    # Compute time difference between consecutive samples for each baboon
    metadata_input['time_diff'] = metadata_input.groupby('baboon_id')['collection_date'].diff().dt.days

    # Calculate the overall average time difference for each baboon
    average_time_diff = metadata_input.groupby('baboon_id')['time_diff'].mean().reset_index()

    # Calculate overall average, median, standard deviation
    # overall_average_time_diff = average_time_diff['time_diff'].mean()
    # print(overall_average_time_diff)
    # overall_median = average_time_diff['time_diff'].median()
    # print(overall_median)
    # overall_std = average_time_diff['time_diff'].std()
    # print(overall_std)

    # Rename columns for clarity
    average_time_diff.columns = ['baboon_id', 'average_days_between_samples']

    # Create a bar plot with custom colors
    plt.figure(figsize=(20, 8))
    palette = sns.color_palette("Dark2", len(average_time_diff))  # Use a colorful palette
    plt.bar(range(1, len(average_time_diff) + 1), average_time_diff['average_days_between_samples'], color=palette)
    # Set the x-axis labels to numbers instead of baboon IDs
    plt.xticks(range(1, len(average_time_diff) + 1), range(1, len(average_time_diff) + 1), fontsize=10)
    plt.yticks(fontsize=16)
    plt.ylabel('Average Days Between Samples', fontsize=18)
    plt.title('Overall Average Time Difference Between Samples per Baboon')
    plt.show()

    return average_time_diff


def plot_microbiome_family_averages(data_input):
    # Exclude non-microbiome columns (assuming microbiome data starts at index 1 and ends at index 61)
    microbiome_data = data_input.iloc[:, 1:62]

    # Calculate the average for each microbiome family
    family_averages = microbiome_data.mean()

    # Plot the averages as a bar graph
    plt.figure(figsize=(14, 8))
    family_averages.plot(kind='bar', color='skyblue')

    # Customize the plot
    plt.title('Average Abundance of Each Microbiome Family')
    plt.xlabel('Microbiome Family')
    plt.ylabel('Average Abundance')
    plt.xticks(rotation=90, fontsize=10)
    plt.yticks(fontsize=12)
    plt.tight_layout()

    # Show the plot
    plt.show()


#####QUESTION 3#####
def ffq_data_PC1_PC2(metadata_input):
    required_columns = ['diet_PC1', 'diet_PC2', 'social_group', 'season']
    if not all(col in metadata_input.columns for col in required_columns):
        raise ValueError("DataFrame must contain the columns: 'diet_PC1', 'diet_PC2', 'social_group', and 'season'")

    # Create a color palette for the social groups
    social_groups = metadata_input['social_group'].unique()
    palette = sns.color_palette('Set2', n_colors=len(social_groups))
    color_map = dict(zip(social_groups, palette))

    # Plot 1: Different Social Groups
    plt.figure(figsize=(10, 8))
    # plt.subplot(1, 2, 1)  # 1 row, 2 columns, 1st subplot
    sns.scatterplot(data=metadata_input, x='diet_PC1', y='diet_PC2', hue='social_group', palette='Set2')
    plt.title('Diet PCA by Social Group', fontsize=16)
    plt.xticks(fontsize=18)
    plt.yticks(fontsize=18)
    plt.xlabel('Principal Component 1 (diet_PC1)', fontsize=16)
    plt.ylabel('Principal Component 2 (diet_PC2)', fontsize=16)
    plt.legend(loc='best', fontsize=16)
    plt.show()

    # Plot 2: Different Seasons
    plt.figure(figsize=(10, 8))
    # plt.subplot(1, 2, 2)  # 1 row, 2 columns, 2nd subplot
    sns.scatterplot(data=metadata_input, x='diet_PC1', y='diet_PC2', hue='season', palette='dark')
    plt.xticks(fontsize=18)
    plt.yticks(fontsize=18)
    plt.title('Diet PCA by Season', fontsize=16)
    plt.xlabel('Principal Component 1 (diet_PC1)', fontsize=16)
    plt.ylabel('Principal Component 2 (diet_PC2)', fontsize=16)
    plt.legend(loc='best', fontsize=16)
    plt.show()

    # Plot separate graphs for each social group
    for group in social_groups:
        plt.figure(figsize=(10, 8))
        group_data = metadata_input[metadata_input['social_group'] == group]
        sns.scatterplot(data=group_data, x='diet_PC1', y='diet_PC2', color=color_map[group])
        plt.title(f'Diet PCA for Social Group: {group}', fontsize=16)
        plt.xticks(fontsize=16)
        plt.yticks(fontsize=16)
        plt.xlabel('Principal Component 1 (diet_PC1)', fontsize=16)
        plt.ylabel('Principal Component 2 (diet_PC2)', fontsize=16)
        # plt.legend([group], loc='best')
        plt.show()

    # Adjust layout and show the plots
    plt.tight_layout()
    plt.show()


def prepare_data(data_input, metadata_input):
    # Merge the train data with metadata on the 'sample' column
    merged_data = pd.merge(data_input, metadata_input, on='sample')

    # Sort by 'baboon_id' and 'collection_date'
    merged_data_sorted = merged_data.sort_values(by=['baboon_id', 'collection_date'])

    # Create a function that applies the split within each group
    def split_group(group):
        train_part_baboon = group.iloc[:-5].copy()
        test_part_baboon = group.iloc[-5:].copy()
        return train_part_baboon, test_part_baboon

    # Apply the function to each group
    train_set_list = []
    test_set_list = []

    for _, group in merged_data_sorted.groupby('baboon_id'):
        train_part, test_part = split_group(group)
        train_set_list.append(train_part)
        test_set_list.append(test_part)

    # Combine the lists into DataFrames
    train_set_res = pd.concat(train_set_list).reset_index(drop=True)
    test_set_res = pd.concat(test_set_list).reset_index(drop=True)

    return train_set_res, test_set_res


def bray_curtis_distance(predicted, actual):
    return braycurtis(predicted, actual)


def naive_predict(train_set_input, test_set_input, method='last_5', avg_or_med='avg'):
    predictions = []
    sample_ids = []
    baboon_ids = []
    microbiome_columns1 = train_set_input.columns[1:62]
    if method == 'last_5':
        for baboon_id in test_set_input['baboon_id'].unique():
            # Get the train and test data for the current baboon
            train_data_baboon = train_set_input[train_set_input['baboon_id'] == baboon_id]
            test_data_baboon = test_set_input[test_set_input['baboon_id'] == baboon_id]

            # Print the last 5 values for the specified baboon
            # if baboon_id in ['Baboon_153', 'Baboon_180']:
            #     print(f"Last 5 values for baboon {baboon_id}:")
            #     print(train_data_baboon[['sample','g_Candidatus_Methanogranum', 'g_Oribacterium']].iloc[-5:])
            #     print("\n")

            # Use the average of the last 5 time points in the train set as the prediction
            avg_composition = train_data_baboon[microbiome_columns1].iloc[-5:].mean(axis=0)

            # Predict for each sample in the test set
            for index, row in test_data_baboon.iterrows():
                predictions.append(avg_composition.values)
                sample_ids.append(row['sample'])
                baboon_ids.append(baboon_id)

    elif method == 'all_baboon':
        for baboon_id in test_set_input['baboon_id'].unique():
            # Get the train data for the current baboon
            train_data_baboon = train_set_input[train_set_input['baboon_id'] == baboon_id]
            test_data_baboon = test_set_input[test_set_input['baboon_id'] == baboon_id]

            # Use the average of all samples in the train set as the prediction
            avg_composition = train_data_baboon[microbiome_columns1].mean(axis=0)

            # Use the median of all samples in the train set as the prediction
            med_composition = train_data_baboon[microbiome_columns1].median(axis=0)

            # Predict for each sample in the test set
            for index, row in test_data_baboon.iterrows():
                if avg_or_med == 'avg':
                    predictions.append(avg_composition.values)
                else:
                    predictions.append(med_composition.values)
                sample_ids.append(row['sample'])
                baboon_ids.append(baboon_id)

    elif method == 'all':
        # Calculate the average of all samples across all baboons
        avg_composition = train_set_input[microbiome_columns1].mean(axis=0)

        # Predict the same composition for all samples in the test set
        for index, row in test_set_input.iterrows():
            predictions.append(avg_composition.values)
            sample_ids.append(row['sample'])
            baboon_ids.append(row['baboon_id'])

    predictions_df = pd.DataFrame(predictions, columns=microbiome_columns1)
    predictions_df['sample'] = sample_ids
    predictions_df['baboon_id'] = baboon_ids

    # for baboon_id in ['Baboon_200']:
    #     baboon_predictions = predictions_df[predictions_df['baboon_id'] == baboon_id]
    #     print("Predictions in the method " + method + f" for baboon {baboon_id}:")
    #     print(baboon_predictions[['g_Candidatus_Methanogranum', 'g_Oribacterium']])
    #     print("\n")

    return predictions_df


def random_predict(train_set_input, test_set_input):
    predictions = []
    sample_ids = []
    baboon_ids = []
    microbiome_columns1 = train_set_input.columns[1:62]

    # Generate random proportions for each microbiome column that sum to 1 for each sample
    for index, row in test_set_input.iterrows():
        # Generate random values
        random_values = np.random.rand(len(microbiome_columns1))

        # Normalize the values so that they sum to 1
        random_composition = random_values / random_values.sum()

        predictions.append(random_composition)
        sample_ids.append(row['sample'])
        baboon_ids.append(row['baboon_id'])

    predictions_df = pd.DataFrame(predictions, columns=microbiome_columns1)
    predictions_df['sample'] = sample_ids
    predictions_df['baboon_id'] = baboon_ids
    return predictions_df


def predict_with_metadata(train_set_input, test_set_input, features):
    predictions = []
    sample_ids = []
    baboon_ids = []
    microbiome_columns1 = train_set_input.columns[1:62]

    for baboon_id in test_set_input['baboon_id'].unique():
        # Get the train and test data for the current baboon
        train_data_baboon = train_set_input[train_set_input['baboon_id'] == baboon_id]
        test_data_baboon = test_set_input[test_set_input['baboon_id'] == baboon_id]

        # Use the specified metadata features as predictors
        X_train = train_data_baboon[features]
        y_train = train_data_baboon[microbiome_columns1]

        # Train the linear regression model
        model = LinearRegression()
        model.fit(X_train, y_train)

        # Predict for each sample in the test set
        X_test = test_data_baboon[features]
        y_pred = model.predict(X_test)

        predictions.extend(y_pred)
        sample_ids.extend(test_data_baboon['sample'].values)
        baboon_ids.extend([baboon_id] * len(test_data_baboon))

    predictions_df = pd.DataFrame(predictions, columns=microbiome_columns1)
    predictions_df['sample'] = sample_ids
    predictions_df['baboon_id'] = baboon_ids

    return predictions_df


def naive_predict_by_season(train_set_input, test_set_input):
    predictions = []
    sample_ids = []
    baboon_ids = []
    microbiome_columns1 = train_set_input.columns[1:62]

    # Initialize dictionaries to store seasonal averages for each baboon
    seasonal_averages = {}

    for baboon_id in train_set_input['baboon_id'].unique():
        # Get the train data for the current baboon
        train_data_baboon = train_set_input[train_set_input['baboon_id'] == baboon_id]

        # Filter the last 10 samples for each season
        wet_samples = train_data_baboon[train_data_baboon['season'] == 'wet'].iloc[-10:]
        dry_samples = train_data_baboon[train_data_baboon['season'] == 'dry'].iloc[-10:]

        # Calculate the average composition for wet and dry seasons
        wet_avg = wet_samples[microbiome_columns1].mean(axis=0)
        dry_avg = dry_samples[microbiome_columns1].mean(axis=0)

        # Store the averages in the dictionary
        seasonal_averages[baboon_id] = {'wet': wet_avg, 'dry': dry_avg}

    # Predict based on the season of the test sample
    for _, row in test_set_input.iterrows():
        baboon_id = row['baboon_id']
        season = row['season']
        if season in seasonal_averages[baboon_id]:
            predictions.append(seasonal_averages[baboon_id][season].values)
        else:
            # Fallback in case there are no wet or dry samples for a particular baboon
            predictions.append(
                seasonal_averages[baboon_id]['wet'].values if season == 'wet' else seasonal_averages[baboon_id][
                    'dry'].values)

        sample_ids.append(row['sample'])
        baboon_ids.append(baboon_id)

    predictions_df = pd.DataFrame(predictions, columns=microbiome_columns1)
    predictions_df['sample'] = sample_ids
    predictions_df['baboon_id'] = baboon_ids

    return predictions_df


def evaluate_predictions(predictions, test_set_input, microbiome_columns_input):
    bray_curtis_distances = []
    for index, row in test_set_input.iterrows():
        actual_composition = row[microbiome_columns_input].values
        predicted_composition = \
            predictions.loc[predictions['sample'] == row['sample'], microbiome_columns_input].values[0]
        distance = bray_curtis_distance(predicted_composition, actual_composition)
        bray_curtis_distances.append(distance)

    average_bray_curtis_distance = sum(bray_curtis_distances) / len(bray_curtis_distances)
    return average_bray_curtis_distance


def analyze_and_plot_most_common_microbiome(data_input, family='most_common'):
    # Step 1: Identify the most common microbiome family
    microbiome_sums = data_input.iloc[:, 1:62].sum()
    if family == 'most_common':
        microbiome = microbiome_sums.idxmax()
    else:
        microbiome = family

    # Step 2: Analyze its distribution
    microbiome_distribution = data_input[microbiome]
    # print(microbiome_distribution.describe())

    # Step 3: Visualize the distribution
    plt.figure(figsize=(10, 6))
    sns.histplot(microbiome_distribution, kde=True, color="skyblue")
    plt.title(f'Distribution of {microbiome} Across All Samples', fontsize=16)
    plt.xlabel(f'Relative Abundance of {microbiome}', fontsize=14)
    plt.ylabel('Frequency', fontsize=14)
    plt.grid(True)
    plt.show()
    return microbiome


def plot_seasonal_correlation(data_input, metadata_input, microbiome_family):
    # Merge data with metadata to include seasonal information
    merged_data = pd.merge(data_input[['sample', microbiome_family]], metadata_input[['sample', 'season']], on='sample')

    # Categorize the microbiome family abundance into above and below 0.3
    merged_data['abundance_category'] = merged_data[microbiome_family].apply(
        lambda x: 'above 0.3' if x > 0.3 else 'below 0.3')

    # Create a combined category for season and abundance
    merged_data['season_abundance'] = merged_data['season'] + ' + ' + merged_data['abundance_category']

    # Count the number of samples in each category
    category_counts = merged_data['season_abundance'].value_counts().reindex(
        ['dry + below 0.3', 'dry + above 0.3', 'wet + below 0.3', 'wet + above 0.3'], fill_value=0)

    # Create a bar plot with swapped colors for wet and dry
    plt.figure(figsize=(10, 6))

    # Plot bars with corresponding labels and swapped colors
    bars = plt.bar(['Dry\nBelow 0.3', 'Dry\nAbove 0.3', 'Wet\nBelow 0.3', 'Wet\nAbove 0.3'],
                   category_counts,
                   color=['lightcoral', 'lightcoral', 'lightblue', 'lightblue'])

    # Add number labels above each column
    for i, bar in enumerate(bars):
        yval = bar.get_height()
        plt.text(bar.get_x() + bar.get_width() / 2, yval + 5, int(yval), ha='center', fontsize=12, fontweight='bold')

    # Adjust the title and labels
    plt.title(f'Distribution of {microbiome_family} by Season and Abundance')
    plt.xlabel('Seasonal and Abundance Category')
    plt.ylabel('Number of Samples')

    # Add a custom legend with swapped labels
    plt.legend([bars[0], bars[2]], ['Dry Season', 'Wet Season'], loc='upper left', fontsize=12)

    plt.show()


path_meta_data = '/Users/eyalcoh/Documents/לימודים/סמסטר ב׳ שנה ג/microbiom workshop/train_metadata (1).csv'
path_data = '/Users/eyalcoh/Documents/לימודים/סמסטר ב׳ שנה ג/microbiom workshop/train_data (2).csv'
metadata = pd.read_csv(path_meta_data)
data = pd.read_csv(path_data)

# time_difference_each_subject(metadata)

# plot_samples_per_baboon(metadata)

# overall_average_time_difference(metadata)

# plot_microbiome_family_averages(data)

# how_many_samples_each_subject(metadata)

# ffq_data_PC1_PC2(metadata)

train_set, test_set = prepare_data(data, metadata)

microbiome_columns = train_set.columns[1:62]

predictions_naive_last_5 = naive_predict(train_set, test_set)
predictions_naive_each_baboon1 = naive_predict(train_set, test_set, 'all_baboon', 'avg')
# predictions_naive_each_baboon2 = naive_predict(train_set, test_set, 'all_baboon', 'med')
predictions_naive_all = naive_predict(train_set, test_set, 'all')
prediction_random = random_predict(train_set, test_set)

bray_curtis_naive_all = evaluate_predictions(predictions_naive_all, test_set, microbiome_columns)
bray_curtis_naive_last_5 = evaluate_predictions(predictions_naive_last_5, test_set, microbiome_columns)
bray_curtis_naive_each_baboon = evaluate_predictions(predictions_naive_each_baboon1, test_set, microbiome_columns)
bray_curtis_random = evaluate_predictions(prediction_random, test_set, microbiome_columns)
# print(bray_curtis_naive_each_baboon_avg)
# print(bray_curtis_naive_each_baboon_med)


# print(predictions_naive)
# print(bray_curtis_naive)

# features = ['diet_PC1', 'diet_PC2', 'season', 'group_size', 'rain_month_mm']
# features = ['diet_PC1', 'diet_PC2']

# Get predictions with metadata
# predictions_ffq = predict_with_metadata(train_set, test_set, features)
# bray_curtis_ffq = evaluate_predictions(predictions_ffq, test_set, microbiome_columns)
# print("Bray curtis ffq:" + str(bray_curtis_ffq))

# Get predictions with season consideration
predictions_seasons = naive_predict_by_season(train_set, test_set)
bray_curtis_seasons = evaluate_predictions(predictions_seasons, test_set, microbiome_columns)
# print("Bray Curtis- last 5 samples from each baboon: " + str(bray_curtis_naive_last_5))
# print("Bray Curtis- all samples from each baboon: " + str(bray_curtis_naive_each_baboon))
# print("Bray Curtis- all baboons all samples average: " + str(bray_curtis_naive_all))
# print("Bray Curtis- random " + str(bray_curtis_random))
# print("Bray curtis seasons: " + str(bray_curtis_seasons))

# PRINTS ALL MOST COMMON MICROBIOME DISTRIBUTION
# most_microbiome = analyze_and_plot_most_common_microbiome(data)
# plot_seasonal_correlation(data, metadata, most_microbiome)

# PRINTS ALL MICROBIOME DISTRIBUTIONS
# microbiome_names = data.columns[1:]
# for name in microbiome_names:
#     analyze_and_plot_most_common_microbiome(data, name)


# plot_seasonal_correlation(data, metadata,'g_Dialister')


#QUESTION 2:

# טבלת השפע (ללא עמודת sample)
abundance_matrix = data.iloc[:, 1:62].values
sample_ids = data['sample'].values
#
# # חישוב Bray-Curtis
bc_matrix = beta_diversity(metric="braycurtis", counts=abundance_matrix, ids=sample_ids)
#
# # ביצוע PCoA
# pcoa_results = pcoa(bc_matrix)
#
# # טבלת תוצאות
# pcoa_df = pcoa_results.samples
# pcoa_df['sample'] = sample_ids
# pcoa_df = pcoa_df.set_index('sample')
#
# # שילוב עם metadata
# pcoa_df['baboon_id'] = metadata.set_index('sample').loc[pcoa_df.index]['baboon_id']
# pcoa_df['season'] = metadata.set_index('sample').loc[pcoa_df.index]['season']
#
# # גרף לפי baboon_id
# sns.scatterplot(x=pcoa_df['PC1'], y=pcoa_df['PC2'], hue=pcoa_df['baboon_id'])
# plt.title('PCoA of Microbiome Samples by Baboon')
# plt.show()
#
# # גרף לפי עונה
# sns.scatterplot(x=pcoa_df['PC1'], y=pcoa_df['PC2'], hue=pcoa_df['season'])
# plt.title('PCoA of Microbiome Samples by Season')
# plt.show()

# meta_data_sorted = metadata.sort_values(['baboon_id', 'collection_date'])
# meta_data_sorted['collection_date'] = pd.to_datetime(meta_data_sorted['collection_date'])
# bc_df = pd.DataFrame(bc_matrix.to_data_frame())
#
# correlations = []
#
# for baboon in meta_data_sorted['baboon_id'].unique():
#     samples = meta_data_sorted[meta_data_sorted['baboon_id'] == baboon]['sample'].tolist()
#     time_diffs = []
#     bc_dists = []
#     for i in range(len(samples)-1):
#         s1, s2 = samples[i], samples[i+1]
#         time_diff = (meta_data_sorted.loc[meta_data_sorted['sample'] == s2, 'collection_date'].values[0] -
#                      meta_data_sorted.loc[meta_data_sorted['sample'] == s1, 'collection_date'].values[0]).astype('timedelta64[D]').astype(int)
#         bc_dist = bc_df.loc[s1, s2]
#         time_diffs.append(time_diff)
#         bc_dists.append(bc_dist)
#     if len(time_diffs) > 1:
#         corr, _ = pearsonr(time_diffs, bc_dists)
#         correlations.append(corr)
#
# print("Average autocorrelation across baboons:", np.nanmean(correlations))

metadata['collection_date'] = pd.to_datetime(metadata['collection_date'])

# חישוב Bray-Curtis אם עדיין לא חישבת:
abundance_matrix = data.iloc[:, 1:62].values
sample_ids = data['sample'].values
bc_matrix = beta_diversity(metric="braycurtis", counts=abundance_matrix, ids=sample_ids)
bc_df = pd.DataFrame(bc_matrix.to_data_frame())

# בבונים עם הכי הרבה דגימות
selected_baboons = ['Baboon_113', 'Baboon_494', 'Baboon_382', 'Baboon_4', 'Baboon_259']

# הגדרת גרפים
plt.figure(figsize=(20, 12))

for i, baboon in enumerate(selected_baboons):
    # סינון הדגימות של הבבון ומיון לפי זמן
    meta_baboon = metadata[metadata['baboon_id'] == baboon].sort_values('collection_date')
    samples = meta_baboon['sample'].tolist()

    time_diffs = []
    bc_dists = []

    # מעבר על זוגות דגימות עוקבות
    for j in range(len(samples) - 1):
        s1, s2 = samples[j], samples[j+1]
        date_s1 = meta_baboon.loc[meta_baboon['sample'] == s1, 'collection_date'].iloc[0]
        date_s2 = meta_baboon.loc[meta_baboon['sample'] == s2, 'collection_date'].iloc[0]
        time_diff = (date_s2 - date_s1).days  # חיסור תאריכים
        bc_dist = bc_df.loc[s1, s2]
        time_diffs.append(time_diff)
        bc_dists.append(bc_dist)

    print(f"Baboon {baboon}: {len(time_diffs)} pairs")

    # חישוב אוטוקורלציה אם יש מספיק זוגות
    if len(time_diffs) > 1:
        corr, _ = pearsonr(time_diffs, bc_dists)
    else:
        corr = None

    # ציור גרף לכל בבון
    plt.subplot(2, 3, i+1)
    plt.scatter(time_diffs, bc_dists, color='blue', alpha=0.7)
    plt.title(f'Baboon {baboon}\nAutocorrelation: {corr:.2f}' if corr else f'Baboon {baboon}\nNot enough data')
    plt.xlabel('Time Difference (days)')
    plt.ylabel('Bray-Curtis Distance')
    plt.grid(True)
    plt.xlim(0, 200)
    plt.ylim(0, 1)

    # קו מגמה (רגרסיה ליניארית)
    if len(time_diffs) > 1:
        z = np.polyfit(time_diffs, bc_dists, 1)
        p = np.poly1d(z)
        plt.plot(np.array(time_diffs), p(np.array(time_diffs)), "r--")

plt.tight_layout()
plt.show()
