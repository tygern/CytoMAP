function reference_more(data, out, image)
% Run the rest of the original: surfaces, Ripley, pseudospace, the gap statistic, image import and
% dimensionality reduction. OUT must already hold what reference_statistics.m saved for DATA.
    here = fileparts(mfilename('fullpath'));
    addpath(genpath(updated_copy(fullfile(here, '..', 'legacy', 'CytoMAP'))));
    addpath(fullfile(here, 'stand-ins'));
    warning('off', 'all');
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
    types = Helper.gate_tag2full(app, Helper.get_gate_tags(app, names{1}), names{1});
    types = types(:);
    channels = Helper.get_channels(app, names{1});
    channels = channels(~ismember(channels, {'X', 'Y', 'Z'}));
    Analysis.raster_scan_backend(app, names, 50, false);

    attempt('pseudospace', @() pseudospace(app, names, types, channels(:), main, out));
    attempt('surfaces', @() surfaces(app, names, out));
    attempt('ripley', @() ripley(app, names, types, main, out));
    attempt('image', @() overlay(app, main, image, out));
    x = readmatrix(fullfile(out, 'cluster-input.csv'));
    attempt('gap', @() gap(x, out));
    z = readmatrix(fullfile(out, 'values-Sample-standardised.csv'));
    maps(z, out);
    disp('done');
end

function attempt(name, work)
    started = tic;
    try
        work();
        fprintf('%s: %.1f s\n', name, toc(started));
    catch problem
        fprintf('%s FAILED: %s\n', name, getReport(problem, 'extended', 'hyperlinks', 'off'));
    end
end

function pseudospace(app, names, types, channels, main, out)
    show = [types; channels];
    ways = {'composition', 'Composition: Number of Cells / Total cells in Neighborhood'
        'raw', 'Cellularity: Number of Cells / Neighborhood'};
    for i = 1:size(ways, 1)
        close(setdiff(findall(groot, 'Type', 'figure'), main));
        Statistics.Pseudospace_backend(app, names, show, types(1:2), 'Raster Scanned Neighborhoods', ...
            ways{i, 2}, 'Combined Plot of all Samples', 'linear', [1 1], [1 -0.5], ...
            30 * ones(1, numel(show)), 'Sample', ways{i, 2});
        lines = flipud(findall(setdiff(findall(groot, 'Type', 'figure'), main), 'Type', 'line'));
        writematrix(cell2mat(arrayfun(@(l) l.YData(:), lines', 'UniformOutput', false)), ...
            fullfile(out, ['pseudospace-' ways{i, 1} '.csv']));
    end
end

function surfaces(app, names, out)
    cells = app.data.(names{1}).AllCells;
    rng(1);
    low = min([cells.X cells.Y cells.Z]); high = max([cells.X cells.Y cells.Z]);
    points = low + rand(3000, 3) .* (high - low);
    writematrix(points, fullfile(out, 'surface-points.csv'));
    % Radius, smallest piece, largest hole, whether 3D.
    tries = [10 0 0 0; 20 0 0 0; 60 0 0 0; 10 500 0 0; 10 0 500 0; 10 300 300 0
        15 0 0 1; 30 0 0 1; 60 0 0 1; 15 2000 0 1; 15 0 2000 1; 15 1000 1000 1];
    sizes = zeros(size(tries, 1), 2); within = zeros(size(points, 1), size(tries, 1));
    for i = 1:size(tries, 1)
        shape = Plt_Helper.surf_create(app, names{1}, 'All', cells, 'X', 'Y', 'Z', tries(i, 1), ...
            'UDS', 'Try', tries(i, 2), tries(i, 3), tries(i, 4));
        if tries(i, 4)
            sizes(i, :) = [volume(shape) surfaceArea(shape)];
            within(:, i) = inShape(shape, points);
        else
            sizes(i, :) = [area(shape) perimeter(shape)];
            within(:, i) = inShape(shape, points(:, 1:2));
        end
    end
    writematrix([tries sizes], fullfile(out, 'surfaces.csv'));
    writematrix(within, fullfile(out, 'surfaces-inside.csv'));

    % Holes just below, at and above the limit, and filling holes before leaving out small pieces.
    sizes = [];
    [x, y] = ndgrid(0:8, 0:8);
    grid = [x(:) y(:)];
    two = 5 * grid(~(ismember(grid(:, 1), [3 5]) & grid(:, 2) == 4), :);
    for limit = [99 100 101], sizes(end + 1) = area(wrap(two, 4.5, 0, limit)); end %#ok
    hollow = grid(any(abs(grid - 4) > 2, 2), :);
    sizes(end + 1) = area(wrap([hollow; grid + 14], 0.9, 50, 50));
    [x, y, z] = ndgrid(0:8, 0:8, 0:8);
    grid = [x(:) y(:) z(:)];
    three = 3 * grid(~(ismember(grid(:, 1), [3 5]) & all(grid(:, 2:3) == 4, 2)), :);
    for limit = [71 72 73], sizes(end + 1) = volume(wrap(three, 2.7, 0, limit)); end %#ok
    writematrix(sizes', fullfile(out, 'surface-limits.csv'));
end

function shape = wrap(points, radius, smallest, largest)
    shape = alphaShape(points, radius);
    shape.RegionThreshold = smallest;
    shape.HoleThreshold = largest;
end

function ripley(app, names, types, main, out)
    % The window writes 'Select All' over the last type if there are as many types as samples.
    % Ours is always in 2D, so flatten the cells before using the original's window.
    for i = 1:numel(names)
        app.data.(names{i}).AllCells.Z(:) = 0;
        Plt_Helper.surf_create(app, names{i}, 'All', app.data.(names{i}).AllCells, 'X', 'Y', 'Z', ...
            60, 'UDS', 'Tissue', 0, 0, 0);
    end
    for area = {'none', 'Tissue'}
        close(setdiff(findall(groot, 'Type', 'figure'), main));
        Ripley_Distribution_Analysis(app);
        window = setdiff(findall(groot, 'Type', 'figure'), main);
        rows = findall(window, 'Type', 'uitable');
        cells = rows.Data;
        for i = 1:size(cells, 1) - 1
            if ~isempty(cells{i, 1}), cells{i, 1} = i <= numel(types); end
            if ~isempty(cells{i, 3}), cells{i, 3} = true; end
        end
        rows.Data = cells;
        choose = findall(window, 'Type', 'uidropdown');
        for c = choose'
            if ismember('Tissue', c.Items), c.Value = area{1}; end
            if ~ismember('Tissue', c.Items), c.Items = [{'None'}, cells{1, 2}]; c.Value = cells{1, 2}; end
        end
        numbers = findall(window, 'Type', 'uinumericeditfield');
        for n = numbers', if n.Value == 2000, n.Value = 105; end, end
        button = findall(window, 'Type', 'uibutton', 'Text', 'Ok');
        button.ButtonPushedFcn(button, []);
        figures = setdiff(findall(groot, 'Type', 'figure'), [main; window]);
        found = {};
        for f = figures'
            for axis = findall(f, 'Type', 'axes')'
                if ~contains(char(axis.Title.String), 'K-Function'), continue; end
                for line = findall(axis, 'Type', 'line')'
                    if strcmp(line.LineStyle, 'none')
                        found(end + 1, :) = {line.DisplayName, ...
                            strjoin(compose('%.15g', line.XData), ' '), ...
                            strjoin(compose('%.15g', line.YData), ' ')}; %#ok
                    end
                end
            end
        end
        writecell(found, fullfile(out, ['ripley-' area{1} '.csv']));
    end
end

function overlay(app, main, image, out)
    close(setdiff(findall(groot, 'Type', 'figure'), main));
    setenv('CYTOMAP_FILE', image);
    Overlay_Confocal_Images(app);
    shown = findall(setdiff(findall(groot, 'Type', 'figure'), main), 'Type', 'image');
    writematrix(shown(1).CData(:, :, 1), fullfile(out, 'image.csv'));
    writematrix([shown(1).XData([1 end]) shown(1).YData([1 end])], fullfile(out, 'image-place.csv'));
end

function gap(x, out)
    rng(0);
    found = evalclusters(x, 'kmeans', 'gap', 'KList', 1:8, 'B', 50);
    writematrix([found.CriterionValues; found.SE; found.ExpectedLogW; found.LogW]', fullfile(out, 'gap.csv'));
    writematrix(found.OptimalK, fullfile(out, 'gap-best.csv'));
end

function maps(z, out)
    folder = fileparts(which('Statistics'));
    addpath(genpath(fullfile(folder, 'Dimensionality Reduction')));
    save = @(y, name) writematrix(real(y), fullfile(out, ['map-' name '.csv']));
    rng(0);
    attempt('pca', @() save(func_pca(z, {'Name', 'Rows'; 'Value', 'complete'; 'x', 'x'}), 'pca'));
    attempt('tscan', @() save(func_tscan(z, {'Column', '2'; 'CovarianceType', 'diagonal'
        'SharedCovariance', 'false'; 'StartCondition', '1'; 'Scale', '100'; 'x', 'x'}), 'tscan'));
    attempt('tsne', @() save(func_tsne(z, {'Distance', 'euclidean'; 'Algorithm', 'barneshut'
        'Exaggeration', '4'; 'Perplexity', '30'; 'Theta', '0.5'; 'x', 'x'}), 'tsne'));
    % The app only passes gamma, which has no effect without pot_method.
    attempt('phate', @() save(phate(z, 't', 20), 'phate'));
    attempt('phate-root', @() save(phate(z, 't', 20, 'pot_method', 'gamma', 'gamma', 0), ...
        'phate-root'));
    attempt('lle', @() save(lle(z', 15, 2)', 'lle'));
    attempt('umap', @() save(slow_umap(z), 'umap'));
end

function y = slow_umap(z)
    % The app asks for Java, which newer versions of MATLAB do not include. This is its own copy.
    found = UMAP('n_neighbors', 30, 'min_dist', 0.3, 'n_components', 2, 'metric', 'euclidean');
    found.method = 'MATLAB';
    y = found.fit_transform(z);
end
