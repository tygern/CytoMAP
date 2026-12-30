function reference_statistics(data, out, radius)
% Run the original's clustering and statistics on a folder of samples, and save what they find.
%
%   matlab -batch "cd matlab-check; reference_statistics('DATA', 'OUT', 50)"
    if nargin < 3, radius = 50; end
    here = fileparts(mfilename('fullpath'));
    addpath(genpath(updated_copy(fullfile(here, '..', 'legacy', 'CytoMAP'))));
    if ~exist('interp', 'file'), addpath(fullfile(here, 'stand-ins')); end
    warning('off', 'all');
    if ~isfolder(out), mkdir(out); end
    app = CytoMAP;
    main = findall(groot, 'Type', 'figure');
    tidy = onCleanup(@() close('all', 'force'));

    folders = dir(fullfile(data, 'S*'));
    names = {folders.name}';
    paths = cell(1, numel(names)); files = cell(1, numel(names));
    for i = 1:numel(names)
        paths{i} = [fullfile(data, names{i}) filesep];
        found = dir([paths{i} '*.csv']);
        files{i} = {found.name};
    end
    dat = IO.get_dat(paths, files, names);
    rows = IO.get_table_data(files, dat, names);
    IO.func_load_execute([], app, dat, files, paths, names{end}, rows);
    groups = [1 1 2 2];
    types = Helper.gate_tag2full(app, Helper.get_gate_tags(app, names{1}), names{1});
    types = types(:);
    channels = Helper.get_channels(app, names{1});
    channels = channels(~ismember(channels, {'X', 'Y', 'Z'}));
    channels = channels(:);
    Analysis.raster_scan_backend(app, names, radius, false);

    % Normalising the samples one by one, and together.
    ways = {'composition', 'Composition: Number of Cells / Total cells in Neighborhood'
        'maximum', 'Global Composition: Number of Cells / Max Cells in Tissue Neighborhoods'
        'fold', 'Global Fold Change: Number of Cells / Mean Cells in Tissue Neighborhoods'
        'standardised', 'Standardize: subtract Mean, divide by standard deviation'};
    for per = {'Sample', 'Dataset'}
        for i = 1:size(ways, 1)
            values = Helper.func_loaddata(app, names, types, channels, [], [], ...
                'Raster Scanned Neighborhoods', ways{i, 2}, per{1}, 1, ways{i, 2});
            writematrix(values, fullfile(out, ['values-' per{1} '-' ways{i, 1} '.csv']));
        end
    end

    % Regions. Give every method the same rows, and note what it decided.
    composition = ways{1, 2};
    x = Helper.func_loaddata(app, names, types, {}, [], [], 'Raster Scanned Neighborhoods', ...
        composition, 'Sample', 1, composition);
    writematrix(x, fullfile(out, 'cluster-input.csv'));
    methods = {'som', 'NN Self Organizing Map'; 'kmeans', 'k-means'
        'mixture', 'Gaussian Distribution Model'};
    app.NReg = 4;
    for i = 1:size(methods, 1)
        rng(0);
        name = methods{i, 1};
        Analysis.TNN_backend(app, names, types, ones(1, numel(types)), {}, [], 'sum(y,2)', ...
            composition, 'Raster Scanned Neighborhoods', methods{i, 2}, ...
            'Manual choice of number of regions', struct('Value', name), 'Sample', composition, 0);
        fprintf('%s done\n', name);
    end
    centres = app.net.som.Network.IW{1};
    writematrix(centres, fullfile(out, 'som-centres.csv'));
    mixture = app.net.mixture.Network;
    writematrix([mixture.ComponentProportion' mixture.mu], fullfile(out, 'mixture-centres.csv'));
    writematrix(reshape(mixture.Sigma, size(x, 2), []), fullfile(out, 'mixture-spread.csv'));
    writematrix([vec2ind(app.net.som.Network(x'))' cluster(mixture, x)], fullfile(out, 'predicted.csv'));

    % How good is each number of regions, for the same divisions?
    rng(0);
    tried = zeros(size(x, 1), 7);
    for k = 1:7, tried(:, k) = kmeans(x, k + 1, 'Replicates', 5); end
    writematrix(tried, fullfile(out, 'tried.csv'));
    one = evalclusters(x, tried, 'DaviesBouldin');
    two = evalclusters(x, tried, 'CalinskiHarabasz');
    writematrix([one.CriterionValues; two.CriterionValues]', fullfile(out, 'criteria.csv'));
    reaches = [0.05 0.1 0.2];
    found = zeros(size(x, 1), numel(reaches));
    for i = 1:numel(reaches), found(:, i) = dbscan(x, reaches(i), 10); end
    writematrix(found, fullfile(out, 'dbscan.csv'));

    for i = 1:numel(names)
        save_table(app, names{i}, app.data.(names{i}).MFIRSN, out, ['scan-' names{i}]);
        save_table(app, names{i}, app.data.(names{i}).AllCells, out, ['cells-' names{i}]);
    end

    % Statistics of the k-means regions.
    close(setdiff(findall(groot, 'Type', 'figure'), main));
    for i = 1:numel(names)
        try
            Statistics.interact_backend(app, names(i), 'kmeans');
        catch problem  % The numbers are kept before they are drawn, which can fail.
            if ~contains(problem.stack(1).name, 'ForceDirectedGraph') && ...
                    ~contains(problem.stack(1).name, 'LineWidth'), rethrow(problem); end
            fprintf('could not draw %s: %s\n', names{i}, problem.message);
        end
        writetable(app.RegInt.(names{i}).kmeans.NTable, fullfile(out, ['borders-' names{i} '.csv']));
    end
    disp('interactions done');

    close(setdiff(findall(groot, 'Type', 'figure'), main));
    picks = struct('Children', struct('Value', {1, 1, 1, 1, 1, 1}));
    Statistics.reg_stats_backend(app, names, types, 'kmeans', picks, channels);
    save_plots(main, out, 'regions');

    % What the correlations below are worked out from, and which sample each row is in.
    [values, ~, places] = Helper.func_loaddata(app, names, types, channels, [], [], ...
        'Raster Scanned Neighborhoods', composition, 'Sample', 1, ways{4, 2});
    owner = zeros(size(values, 1), 1);
    for i = 1:numel(names), owner(places{i}{1}(1):places{i}{1}(2)) = i; end
    values = round(values, 9);  % So that rounding cannot split ties, which changes ranks.
    writematrix([owner values], fullfile(out, 'correlation-values.csv'));
    for kind = {'Pearson', 'Spearman', 'Kendall'}
        for i = 0:numel(names)
            rows = owner == i | i == 0;
            [r, p] = corr(values(rows, :), 'Type', kind{1});
            writematrix([r; p], fullfile(out, sprintf('corr-%s-%d.csv', kind{1}, i)));
        end
    end

    kinds = {'Pearson', 'Pearson Correlation Coefficient'; 'Spearman', 'Spearman Correlation Coefficient'
        'Kendall', 'Kendall Correlation Coefficient'; 'Covariance', 'Covariance'
        'Average in each region', 'Conditional Phenotype/Channel value given region'
        'Fold change weighted average', 'Conditional Phenotype/Channel value given Phenotype/Channel'};
    for i = 1:size(kinds, 1)
        for which = {'Combined Heatmap of all Samples', 'Individual Heatmap for each Sample'}
            close(setdiff(findall(groot, 'Type', 'figure'), main));
            Statistics.CellInteraction_backend(app, ones(1, 4), 1:4, names, ones(1, 4), types, ...
                channels, 'kmeans', composition, which{1}, 'linear', kinds{i, 2}, 'linear', 1, 'Sample');
            label = extractBefore(which{1}, ' ');
            save_plots(main, out, ['correlation-' label '-' kinds{i, 1}]);
        end
    end
    disp('correlation done');

    % What to divide by, then a heatmap of percentages or of numbers.
    parts = {'number', [0 0 0 0 0 1 0 0 1]; 'percentage', [0 0 0 0 0 1 0 1 0]
        'by-mean', [0 1 0 0 0 1 0 0 1]; 'by-median', [0 0 1 0 0 1 0 1 0]
        'by-volume', [1 0 0 0 0 1 0 0 1]};
    for i = 1:size(parts, 1)
        close(setdiff(findall(groot, 'Type', 'figure'), main));
        Statistics.cellularity_backend(app, names, types, false(numel(types), 1), groups, ...
            ones(1, 4), zeros(1, 4), logical(parts{i, 2}));
        save_plots(main, out, ['cellularity-' parts{i, 1}]);
    end
    % The volume that it divided by.
    sizes = zeros(numel(names), 1);
    for i = 1:numel(names)
        cells = app.data.(names{i}).AllCells;
        [~, sizes(i)] = boundary([cells.X cells.Y cells.Z], 0.5);
    end
    writematrix(sizes, fullfile(out, 'outline-sizes.csv'));
    disp('done');
end

function save_plots(main, out, name)
    % The numbers in every plot that is open, in the order that they were made.
    figures = setdiff(findall(groot, 'Type', 'figure'), main);
    [~, order] = sort([figures.Number]);
    figures = figures(order);
    maps = 0;
    lines = {};
    for i = 1:numel(figures)
        for map = findall(figures(i), 'Type', 'heatmap')'
            maps = maps + 1;
            writematrix(map.ColorData, fullfile(out, sprintf('%s-map%d.csv', name, maps)));
        end
        for axis = findall(figures(i), 'Type', 'axes')'
            for line = findall(axis, 'Type', 'line')'
                if ~isempty(line.DisplayName) && ~isempty(line.YData)
                    title = regexprep(strjoin(cellstr(axis.Title.String)), ',', '');
                    lines(end + 1, :) = {i, title, line.DisplayName, strjoin(compose('%.15g', line.YData(:)'), ' ')}; %#ok
                end
            end
        end
    end
    if ~isempty(lines), writecell(lines, fullfile(out, [name '-lines.csv'])); end
end
